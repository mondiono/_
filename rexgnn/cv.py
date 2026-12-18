"""Cross-validation splits and the per-fold pipeline, one function per stage.

Per fold (outer test S_te, inner-train S_tr, inner-val S_va):

    Stage 1  train encoder on S_tr, early stop on S_va CE, test once on S_te
    Stage 2  (R-GCN) train explainer heads label-free, explain all samples, fidelity@k on S_te
    Stage 3  mine / prune / pool / select rules with S_tr labels only; report on S_tr and S_te
    Stage 4  train REx-Greedy and REx-Beam with this fold's rules; test once on S_te; RSR on S_te
    Stage 5  sensitivity to lambda: retrain REx-Beam with this fold's *stored* Beam rules for each
             lambda_rule = lambda_expl = lambda; test once on S_te (a curve, never used to pick lambda)

Rules are always extracted post hoc from the fold's own baseline R-GCN (after head training) and are
passed only to that fold's REx-GNN. With ``explainer.run_untrained_ablation: false`` (default) the
untrained-head branch of Stages 2-4 is skipped.

Every fold-run writes one JSON file; existing files are skipped (resumable).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import resolve
from .data import Graph, load_graph
from .explain import (explain_all, explainer_edge_logits, explanation_index, fidelity_at_k,
                      train_explainer_heads, untrained_head_copy)
from .rules import (build_candidate_pool, build_condition_matches, coverage_curve, mine_rules,
                    prune_minimal_rules, rule_condition_index, rule_firing_matrix, rule_satisfaction,
                    rule_set_quality, select_rules_beam, select_rules_greedy, select_rules_topk)
from .train import evaluate, setup_determinism, train_model

STRATEGIES = ("topk", "greedy", "beam")
HEADS = ("trained", "untrained")


def heads_to_run(cfg: dict) -> tuple[str, ...]:
    """Explainer-head variants of this run: trained always, untrained only for the ablation."""
    return HEADS if cfg["explainer"].get("run_untrained_ablation", False) else ("trained",)


# ---------------------------------------------------------------- splits

def make_splits(labels: np.ndarray, cfg: dict) -> list[dict]:
    """Outer StratifiedKFold(5, shuffle, 42); inner 85/15 split with random_state 42 + fold (folds 1..5)."""
    c = cfg["cv"]
    outer = StratifiedKFold(n_splits=c["n_splits"], shuffle=True, random_state=c["random_state"])
    splits = []
    for fold, (train_idx, test_idx) in enumerate(outer.split(np.arange(len(labels)), labels), start=1):
        inner_train, inner_val = train_test_split(train_idx, test_size=c["inner_val_size"],
                                                  stratify=labels[train_idx],
                                                  random_state=c["inner_random_state"] + fold)
        splits.append({"fold": fold, "train": inner_train.tolist(), "val": inner_val.tolist(),
                       "test": test_idx.tolist()})
    return splits


def get_split(splits: list[dict], fold: int) -> dict:
    s = next(s for s in splits if s["fold"] == fold)
    return {"fold": fold, "train": np.array(s["train"]), "val": np.array(s["val"]), "test": np.array(s["test"])}


def model_seed(seed: int, fold: int) -> int:
    return seed * 100 + fold


def save_splits(cfg: dict) -> dict:
    """Compute splits for every dataset, check them against any saved copy, save to splits.json."""
    splits = {}
    for name, d in cfg["datasets"].items():
        graph = load_graph(name, str(resolve(d["path"])))
        splits[name] = make_splits(graph.labels, cfg)
    path = Path(cfg["out_dir"]) / "splits.json"
    if path.exists():
        with open(path) as f:
            assert json.load(f) == splits, f"{path} differs from freshly computed splits"
    write_json(path, splits)
    return splits


def load_splits(cfg: dict) -> dict:
    with open(Path(cfg["out_dir"]) / "splits.json") as f:
        return json.load(f)


# ---------------------------------------------------------------- Stage 1

def stage1_train_encoder(graph: Graph, split: dict, encoder: str, seed: int, cfg: dict):
    """Stage 1: train one encoder on S_tr (early stop on S_va CE) and test once on S_te."""
    model, info = train_model(graph, split, encoder, seed, cfg)
    metrics, preds = evaluate(model, graph, split["test"])
    return model, {**metrics, **info}, preds


# ---------------------------------------------------------------- Stage 2

def stage2_explain(graph: Graph, model, split: dict, seed: int, cfg: dict, index: dict) -> dict:
    """Stage 2: post-hoc heads (no labels), explanations, fidelity@k on S_te (untrained heads only for the ablation)."""
    heads = heads_to_run(cfg)
    untrained = untrained_head_copy(model)               # heads still at initialisation
    head_info = train_explainer_heads(model, graph, split["train"], cfg)
    z = {"trained": explainer_edge_logits(model, graph).numpy()}
    if "untrained" in heads:
        z["untrained"] = explainer_edge_logits(untrained, graph).numpy()
    rng = np.random.default_rng(seed)
    fidelity = {}
    for k in cfg["explainer"]["fidelity_k"]:
        fidelity[str(k)] = {h: fidelity_at_k(model, graph, index, z[h], split["test"], k) for h in heads}
        fidelity[str(k)]["random"] = fidelity_at_k(model, graph, index, None, split["test"], k, rng)
    steps, conds = {}, {}
    for h in heads:
        steps[h], conds[h] = explain_all(graph, torch.as_tensor(z[h]), index, cfg["explanation"])
    return {"explainer": head_info, "fidelity": fidelity, "steps": steps, "conditions": conds}


# ---------------------------------------------------------------- Stage 3

def stage3_rules(graph: Graph, cond_sets: list[set[str]], baseline_preds: np.ndarray,
                 split: dict, cfg: dict) -> dict:
    """Stage 3: mine, prune, pool and select rules using S_tr labels only; evaluate rule sets on S_tr and S_te."""
    c = cfg["rules"]
    labels, train, test = graph.labels, split["train"], split["test"]
    mined = mine_rules(cond_sets, labels, baseline_preds, train, c)
    pruned, _ = prune_minimal_rules(mined, c)
    pool = build_candidate_pool(pruned, c)
    pool_conditions = sorted({cond for r in pool for cond in r["pattern"]})
    matches = build_condition_matches(graph, pool_conditions, cfg["explanation"])
    fire = rule_firing_matrix(matches, pool)

    k = c["k_train"]
    greedy, greedy_trace = select_rules_greedy(pool, fire, labels, train, k, c["alpha"], c["beta"])
    beam, beam_trace = select_rules_beam(pool, fire, labels, train, k, c["beam_width"], c["alpha"], c["beta"])
    selected = {"topk": select_rules_topk(pool, k), "greedy": greedy, "beam": beam}

    out = {
        "n_mined": len(mined), "n_after_pruning": len(pruned), "pool_size": len(pool),
        "pool": [rule_record(r, fire[:, i], labels, train, test) for i, r in enumerate(pool)],
        "selected": {s: selected[s] for s in STRATEGIES},
        "quality_k": {s: {"train": rule_set_quality(fire, selected[s], labels, train),
                          "test": rule_set_quality(fire, selected[s], labels, test)} for s in STRATEGIES},
        "curves": {s: coverage_curve(s, pool, fire, labels, train, test, c) for s in STRATEGIES},
        "greedy_trace": greedy_trace, "beam_trace": beam_trace,
    }
    return out


def rule_record(rule: dict, fires: np.ndarray, labels: np.ndarray, train: np.ndarray, test: np.ndarray) -> dict:
    """JSON-friendly rule with its inner-train statistics and its structural firing counts."""
    rec = {k: v for k, v in rule.items() if k != "pattern"}
    rec["pattern"] = list(rule["pattern"])
    rec["train_fired"] = int(fires[train].sum())
    rec["train_fired_malware"] = int((fires[train] & (labels[train] == 1)).sum())
    rec["test_fired"] = int(fires[test].sum())
    rec["test_fired_malware"] = int((fires[test] & (labels[test] == 1)).sum())
    return rec


def rules_for_training(stage3: dict, strategy: str) -> list[dict]:
    """The selected rules of one strategy, as passed to the REx-GNN trainer."""
    return [{"pattern": tuple(stage3["pool"][i]["pattern"]), "label": stage3["pool"][i]["label"]}
            for i in stage3["selected"][strategy]]


# ---------------------------------------------------------------- Stage 4

def prepare_rules(graph: Graph, rules: list[dict], cfg: dict) -> tuple[dict, np.ndarray]:
    """Structural matches of a rule list, packed for the trainer, plus its hard firing matrix."""
    conditions = sorted({c for r in rules for c in r["pattern"]})
    matches = build_condition_matches(graph, conditions, cfg["explanation"])
    packed = {"matches": matches, "conds": rule_condition_index(matches, rules),
              "labels": [r["label"] for r in rules]}
    return packed, rule_firing_matrix(matches, rules)


def stage4_rex(graph: Graph, split: dict, rules: list[dict], seed: int, cfg: dict) -> dict:
    """Stage 4: train REx-GNN from scratch with this fold's rules, test once on S_te, RSR on S_te."""
    packed, fire = prepare_rules(graph, rules, cfg)
    model, info = train_model(graph, split, "rgcn", seed, cfg, rules=packed)
    metrics, preds = evaluate(model, graph, split["test"])
    rsr = rule_satisfaction(fire, packed["labels"], preds, split["test"])
    return {**metrics, **info, "rules": [list(r["pattern"]) for r in rules], "rsr": rsr,
            "test_preds": preds[split["test"]].tolist(),
            "test_fire_counts": fire[split["test"]].sum(axis=1).tolist()}


# ---------------------------------------------------------------- Stage 5

def stored_rules(pipeline: dict, strategy: str) -> list[dict]:
    """The rules this fold's REx-GNN was trained with in Stage 4 (trained heads), with their labels from the pool."""
    labels = {tuple(p["pattern"]): p["label"] for p in pipeline["rules"]["trained"]["pool"]}
    return [{"pattern": tuple(r), "label": labels[tuple(r)]} for r in pipeline["rex"][f"{strategy}_trained"]["rules"]]


def with_lambda(cfg: dict, lam: float) -> dict:
    """Copy of cfg with lambda_rule = lambda_expl = lam."""
    return {**cfg, "rex": {**cfg["rex"], "lambda_rule": lam, "lambda_expl": lam}}


def stage5_sensitivity(graph: Graph, split: dict, pipeline: dict, seed: int, lam: float, cfg: dict) -> dict:
    """Stage 5: REx-GNN with this fold's stored rules and lambda_rule = lambda_expl = lam.

    Same split, model seed and initialisation as Stages 1 and 4; early stopping on inner-val CE;
    the outer test fold is used once. No rule is re-mined or re-selected.
    """
    strategy = cfg["sensitivity"]["strategy"]
    rules = stored_rules(pipeline, strategy)
    rec = stage4_rex(graph, split, rules, model_seed(seed, split["fold"]), with_lambda(cfg, lam))
    return {"dataset": graph.name, "strategy": strategy, "lambda": lam, "seed": seed, "fold": split["fold"],
            "model_seed": model_seed(seed, split["fold"]), "test_labels": graph.labels[split["test"]].tolist(), **rec}


# ---------------------------------------------------------------- one fold-run

def run_stages_1_to_3(graph: Graph, split: dict, seed: int, cfg: dict):
    """Baseline R-GCN, explainer and rule selection for one fold-run (used by the pipeline and the leakage test)."""
    s = model_seed(seed, split["fold"])
    index = explanation_index(graph, cfg["explanation"])
    model, baseline, preds = stage1_train_encoder(graph, split, "rgcn", s, cfg)
    stage2 = stage2_explain(graph, model, split, s, cfg, index)
    stage3 = {h: stage3_rules(graph, stage2["conditions"][h], preds, split, cfg) for h in heads_to_run(cfg)}
    return model, baseline, preds, stage2, stage3


def run_pipeline(graph: Graph, split: dict, seed: int, cfg: dict) -> dict:
    """Stages 1-4 for one (seed, fold) on a dataset with explanations."""
    start = time.time()
    s = model_seed(seed, split["fold"])
    test = split["test"]
    _, baseline, preds, stage2, stage3 = run_stages_1_to_3(graph, split, seed, cfg)

    rex, baseline_rsr = {}, {}
    for h in heads_to_run(cfg):
        for strategy in ("greedy", "beam"):
            rules = rules_for_training(stage3[h], strategy)
            name = f"{strategy}_{h}"
            rex[name] = stage4_rex(graph, split, rules, s, cfg)
            _, fire = prepare_rules(graph, rules, cfg)
            baseline_rsr[name] = rule_satisfaction(fire, [r["label"] for r in rules], preds, test)

    return {
        "dataset": graph.name, "seed": seed, "fold": split["fold"], "model_seed": s,
        "baseline": baseline, "baseline_test_preds": preds[test].tolist(),
        "test_idx": test.tolist(), "test_labels": graph.labels[test].tolist(),
        "explainer": stage2["explainer"], "fidelity": stage2["fidelity"],
        "test_explanations": {str(int(i)): compact_steps(stage2["steps"]["trained"][int(i)]) for i in test},
        "rules": stage3, "rex": rex, "baseline_rsr": baseline_rsr,
        "seconds": round(time.time() - start, 1),
    }


def compact_steps(steps: list[dict]) -> list[list]:
    """[src_type, relation, dst_type, score] per explanation edge."""
    return [[st["src_type"], st["relation"], st["dst_type"], st["score"]] for st in steps]


# ---------------------------------------------------------------- jobs

def list_jobs(cfg: dict, datasets: list[str] | None = None, encoders: list[str] | None = None) -> list[dict]:
    """All fold-run jobs of the current mode. On explain datasets the R-GCN run is part of the pipeline job."""
    jobs = []
    for name, d in cfg["datasets"].items():
        if datasets and name not in datasets:
            continue
        for seed in cfg["run_seeds"]:
            for fold in cfg["run_folds"]:
                for enc in cfg["encoders"]:
                    if encoders and enc not in encoders:
                        continue
                    kind = "pipeline" if (d["explain"] and enc == "rgcn") else "encoder"
                    jobs.append({"kind": kind, "dataset": name, "encoder": enc, "seed": seed, "fold": fold})
    return jobs


def list_sensitivity_jobs(cfg: dict, datasets: list[str] | None = None) -> list[dict]:
    """Stage 5 jobs: one per (explain dataset, lambda, seed, fold). They need the Stage 4 pipeline files."""
    return [{"kind": "sensitivity", "dataset": name, "lambda": lam, "seed": seed, "fold": fold}
            for name, d in cfg["datasets"].items() if d["explain"] and (not datasets or name in datasets)
            for lam in cfg["sensitivity"]["lambdas"] for seed in cfg["run_seeds"] for fold in cfg["run_folds"]]


def sensitivity_path(out_dir: str, dataset: str, strategy: str, lam: float, seed: int, fold: int) -> Path:
    return Path(out_dir) / "runs" / "sensitivity" / f"{dataset}_{strategy}_lambda{lam:g}_s{seed}_f{fold}.json"


def stage1_path(out_dir: str, dataset: str, encoder: str, seed: int, fold: int) -> Path:
    return Path(out_dir) / "runs" / "stage1" / f"{dataset}_{encoder}_s{seed}_f{fold}.json"


def pipeline_path(out_dir: str, dataset: str, seed: int, fold: int) -> Path:
    return Path(out_dir) / "runs" / "pipeline" / f"{dataset}_s{seed}_f{fold}.json"


def job_done(job: dict, cfg: dict) -> bool:
    if job["kind"] == "sensitivity":
        return sensitivity_path(cfg["out_dir"], job["dataset"], cfg["sensitivity"]["strategy"], job["lambda"],
                                job["seed"], job["fold"]).exists()
    p = stage1_path(cfg["out_dir"], job["dataset"], job["encoder"], job["seed"], job["fold"])
    if job["kind"] == "pipeline":
        return p.exists() and pipeline_path(cfg["out_dir"], job["dataset"], job["seed"], job["fold"]).exists()
    return p.exists()


def run_job(job: dict, cfg: dict) -> str:
    """Run one fold-run job and write its JSON file(s). Skips finished jobs."""
    if job_done(job, cfg):
        return f"skip {job}"
    setup_determinism(cfg["runtime"]["num_threads"])
    d = cfg["datasets"][job["dataset"]]
    graph = load_graph(job["dataset"], str(resolve(d["path"])))
    split = get_split(load_splits(cfg)[job["dataset"]], job["fold"])
    start = time.time()
    if job["kind"] == "sensitivity":
        pipeline = read_json(pipeline_path(cfg["out_dir"], job["dataset"], job["seed"], job["fold"]))
        record = stage5_sensitivity(graph, split, pipeline, job["seed"], job["lambda"], cfg)
        write_json(sensitivity_path(cfg["out_dir"], job["dataset"], record["strategy"], job["lambda"],
                                    job["seed"], job["fold"]), record)
        return f"done {job} in {time.time() - start:.0f}s"
    if job["kind"] == "pipeline":
        record = run_pipeline(graph, split, job["seed"], cfg)
        stage1 = {**record["baseline"], "test_preds": record["baseline_test_preds"]}
        write_json(pipeline_path(cfg["out_dir"], job["dataset"], job["seed"], job["fold"]), record)
    else:
        s = model_seed(job["seed"], job["fold"])
        _, stage1, preds = stage1_train_encoder(graph, split, job["encoder"], s, cfg)
        stage1["test_preds"] = preds[split["test"]].tolist()
    stage1.update({k: job[k] for k in ("dataset", "encoder", "seed", "fold")})
    stage1["model_seed"] = model_seed(job["seed"], job["fold"])
    write_json(stage1_path(cfg["out_dir"], job["dataset"], job["encoder"], job["seed"], job["fold"]), stage1)
    return f"done {job} in {time.time() - start:.0f}s"


def _run_job_star(args):
    return run_job(*args)


def run_jobs(jobs: list[dict], cfg: dict, workers: int = 1, log=print) -> None:
    """Run jobs, in parallel worker processes if workers > 1 (results do not depend on workers)."""
    todo = [j for j in jobs if not job_done(j, cfg)]
    log(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    if workers <= 1:
        for j in todo:
            log(run_job(j, cfg))
        return
    with mp.get_context("spawn").Pool(workers) as pool:
        for msg in pool.imap_unordered(_run_job_star, [(j, cfg) for j in todo]):
            log(msg)


def write_json(path: Path, obj) -> None:
    """Write JSON atomically (tmp file + rename) so an interrupted run leaves no half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def read_json(path: Path):
    with open(path) as f:
        return json.load(f)
