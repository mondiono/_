"""Per-sample evaluation of the stored PE Malware fold-runs on subsets of the test fold.

For every fold-run of outputs_pe/runs/pipeline the script
  1. retrains the baseline R-GCN and the explainer heads exactly as the pipeline did (same seed, split and
     config) and checks that the stored results are reproduced (test predictions, metrics, fidelity@k);
  2. computes, per test sample, whether the prediction is unchanged under the keep-top-k mask, for the
     trained heads, the untrained heads and the random ranking (same random stream as the pipeline);
  3. evaluates every test metric on three sets of test samples:
         all        every test sample of the fold (the stored numbers),
         no_twin    test samples without a sample with identical facts in training or validation,
         with_twin  the other test samples
     for the baseline, REx-GNN (Greedy, Beam), the lambda sweep, rule-set quality (Top-K, Greedy, Beam),
     RSR and fidelity@k;
  4. counts the samples without a has_action edge and gives the coverage of the selected rules separately
     for samples with and without actions.

No model, rule or threshold is selected here; rules are the stored ones. Test labels are used only for the
test metrics. Output: outputs_pe/posthoc/PE_s{seed}_f{fold}.json (existing files are skipped).

Usage: python scripts/pe_posthoc.py [--workers 5]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from rexgnn.config import load_config, resolve  # noqa: E402
from rexgnn.cv import (STRATEGIES, get_split, load_splits, model_seed, pipeline_path, read_json, sensitivity_path,
                       stage1_train_encoder, write_json)  # noqa: E402
from rexgnn.data import load_graph  # noqa: E402
from rexgnn.explain import (explainer_edge_logits, explanation_index, keep_topk_mask, train_explainer_heads,
                            untrained_head_copy)  # noqa: E402
from rexgnn.rules import build_condition_matches, rule_firing_matrix, rule_satisfaction, rule_set_quality  # noqa: E402
from rexgnn.train import classification_metrics, setup_determinism  # noqa: E402

OUT = ROOT / "outputs_pe" / "posthoc"
SETS = ("all", "no_twin", "with_twin")


def twin_free(fold: int) -> tuple[np.ndarray, np.ndarray]:
    tw = json.load(open(ROOT / "outputs_pe" / "twins.json"))["PE"]["levels"]["type"]["folds"]
    row = next(r for r in tw if r["fold"] == fold)
    return np.array(sorted(row["test_without_twin"])), np.array(sorted(row["test_with_twin"]))


@torch.no_grad()
def unchanged_flags(model, graph, index, z, k, rng=None) -> np.ndarray:
    """Per sample: prediction unchanged under the keep-top-k mask (the per-sample form of fidelity_at_k)."""
    model.eval()
    full = model(graph.edge_index, graph.edge_type)[0][graph.sample_global].argmax(-1)
    mask = keep_topk_mask(graph, index, z, k, rng)
    masked = model(graph.edge_index, graph.edge_type, edge_mask=mask)[0][graph.sample_global].argmax(-1)
    return (full == masked).numpy()


def fires(graph, patterns: list[tuple], cfg: dict) -> np.ndarray:
    conds = sorted({c for p in patterns for c in p})
    return rule_firing_matrix(build_condition_matches(graph, conds, cfg["explanation"]), [{"pattern": p} for p in patterns])


def run_job(job: tuple[int, int]) -> str:
    seed, fold = job
    path = OUT / f"PE_s{seed}_f{fold}.json"
    if path.exists():
        return f"skip s{seed} f{fold}"
    start = time.time()
    cfg = load_config(ROOT / "config" / "pe_malware.yaml")
    setup_determinism(cfg["runtime"]["num_threads"])
    g = load_graph("PE", str(resolve(cfg["datasets"]["PE"]["path"])))
    split = get_split(load_splits(cfg)["PE"], fold)
    stored = read_json(pipeline_path(cfg["out_dir"], "PE", seed, fold))
    y, train, test = g.labels, split["train"], split["test"]
    no_twin, with_twin = twin_free(fold)
    assert set(no_twin) | set(with_twin) == set(test.tolist()) and not set(no_twin) & set(with_twin)
    sets = {"all": test, "no_twin": no_twin, "with_twin": with_twin}
    s = model_seed(seed, fold)

    # ---- 1. reproduce Stage 1 and Stage 2
    model, base, preds = stage1_train_encoder(g, split, "rgcn", s, cfg)
    checks = {"baseline_test_preds": preds[test].tolist() == stored["baseline_test_preds"],
              "baseline_metrics": all(base[m] == stored["baseline"][m] for m in
                                      ("accuracy", "precision", "recall", "fp_rate", "f1", "best_epoch", "best_val_loss"))}
    index = explanation_index(g, cfg["explanation"])
    untrained = untrained_head_copy(model)
    head_info = train_explainer_heads(model, g, train, cfg)
    z = {"trained": explainer_edge_logits(model, g).numpy(), "untrained": explainer_edge_logits(untrained, g).numpy()}
    rng = np.random.default_rng(s)                       # the pipeline's random stream: one draw per k, in order
    flags = {}
    for k in cfg["explainer"]["fidelity_k"]:
        flags[str(k)] = {h: unchanged_flags(model, g, index, z[h], k) for h in ("trained", "untrained")}
        flags[str(k)]["random"] = unchanged_flags(model, g, index, None, k, rng)
    # float32 mean, as fidelity_at_k computes it
    f32 = lambda v: float(torch.as_tensor(v).float().mean())  # noqa: E731
    checks["fidelity"] = all(f32(flags[k][h][test]) == stored["fidelity"][k][h]
                             for k in flags for h in ("trained", "random"))
    checks["explainer_history"] = head_info["history"] == stored["explainer"]["history"]
    if not all(checks.values()):
        raise RuntimeError(f"s{seed} f{fold}: stored results not reproduced: {checks}")
    fidelity = {name: {k: {h: float(v[idx].mean()) for h, v in fl.items()} for k, fl in flags.items()}
                for name, idx in sets.items()}

    # edges of each sample that the explanation may rank, and ties of the trained scores at the cut
    sample_edges = index["sample_edges"]
    n_edges = np.array([len(sample_edges.get(int(n), ())) for n in g.sample_global])
    budget = cfg["explanation"]["top_sample_edges"]
    tie_at_cut = 0
    for i in test:
        e = sample_edges.get(int(g.sample_global[i]), np.zeros(0, np.int64))
        if len(e) > budget:
            zs = np.sort(z["trained"][e])[::-1]
            tie_at_cut += bool(zs[budget - 1] == zs[budget])
    mask_stats = {h: {"mean_sigmoid": float(torch.sigmoid(torch.as_tensor(z[h])).mean()),
                      "std_logit_on_sample_edges": float(np.std(np.concatenate([z[h][e] for e in sample_edges.values()])))}
                  for h in z}

    # ---- 2. classification metrics on the subsets (stored test predictions)
    pos = {int(i): j for j, i in enumerate(test)}
    def sub(pred_list, idx):
        p = np.array(pred_list)[[pos[int(i)] for i in idx]]
        return classification_metrics(y[idx], p)
    models = {"baseline": stored["baseline_test_preds"], **{v: r["test_preds"] for v, r in stored["rex"].items()}}
    lam_files = {}
    for lam in cfg["sensitivity"]["lambdas"]:
        p = sensitivity_path(cfg["out_dir"], "PE", cfg["sensitivity"]["strategy"], lam, seed, fold)
        if p.exists():
            lam_files[lam] = read_json(p)
    classification = {name: {m: sub(pl, idx) for m, pl in models.items()} for name, idx in sets.items()}
    for name in ("all",):                                 # stored numbers are the "all" numbers
        assert all(classification[name]["baseline"][k] == stored["baseline"][k] for k in ("accuracy", "f1"))

    # ---- 3. rules: quality and RSR on the subsets
    pool = stored["rules"]["trained"]["pool"]
    selected = stored["rules"]["trained"]["selected"]
    fire = fires(g, [tuple(p["pattern"]) for p in pool], cfg) if pool else np.zeros((g.n_samples, 0), bool)
    quality = {name: {st: rule_set_quality(fire, selected[st], y, idx) for st in STRATEGIES} for name, idx in sets.items()}
    quality["train"] = {st: rule_set_quality(fire, selected[st], y, train) for st in STRATEGIES}
    assert all(quality["all"][st] == stored["rules"]["trained"]["quality_k"][st]["test"] for st in STRATEGIES)
    full_preds = {"baseline": preds}
    rsr = {name: {} for name in sets}
    for v, r in stored["rex"].items():
        strategy = v.split("_")[0]
        cols = selected[strategy]
        assert [pool[i]["pattern"] for i in cols] == r["rules"]
        labels_r = [pool[i]["label"] for i in cols]
        p_full = preds.copy()
        p_full[test] = np.array(r["test_preds"])
        for name, idx in sets.items():
            rsr[name][v] = {"rex": rule_satisfaction(fire[:, cols], labels_r, p_full, idx),
                            "baseline": rule_satisfaction(fire[:, cols], labels_r, preds, idx)}
        assert rsr["all"][v]["rex"] == r["rsr"] and rsr["all"][v]["baseline"] == stored["baseline_rsr"][v]
    sens = {name: {} for name in sets}
    beam_cols = selected["beam"]
    for lam, r in lam_files.items():
        p_full = preds.copy()
        p_full[test] = np.array(r["test_preds"])
        for name, idx in sets.items():
            sens[name][str(lam)] = {**sub(r["test_preds"], idx),
                                    "rsr": rule_satisfaction(fire[:, beam_cols], [pool[i]["label"] for i in beam_cols], p_full, idx)}
        assert sens["all"][str(lam)]["rsr"] == r["rsr"] and sens["all"][str(lam)]["accuracy"] == r["accuracy"]

    # ---- 4. samples without actions
    rel = g.relation_names[g.rel]
    has_action = np.zeros(g.n_samples, bool)
    s_off = int(g.sample_global[0])
    for e in np.where(rel == "has_action")[0]:
        has_action[int(g.src[e]) - s_off] = True
    def action_split(idx):
        out = {}
        for st in STRATEGIES:
            cov = fire[:, selected[st]].any(axis=1) if selected[st] else np.zeros(g.n_samples, bool)
            row = {}
            for tag, m in (("with_actions", has_action[idx]), ("without_actions", ~has_action[idx])):
                ii = idx[m]
                mal, ben = ii[y[ii] == 1], ii[y[ii] == 0]
                row[tag] = {"samples": int(len(ii)), "malware": int(len(mal)), "benign": int(len(ben)),
                            "malware_covered": int(cov[mal].sum()), "benign_triggered": int(cov[ben].sum()),
                            "malware_coverage": float(cov[mal].mean()) if len(mal) else None,
                            "benign_trigger_rate": float(cov[ben].mean()) if len(ben) else None}
            out[st] = row
        return out
    def n_action_rules(st):
        pats = [pool[i]["pattern"] for i in selected[st]]
        return {"rules": len(pats), "rules_with_action_condition": sum(any(c.startswith("has_action(") for c in p) for p in pats),
                "rules_with_only_action_conditions": sum(all(c.startswith("has_action(") for c in p) for p in pats)}
    actions = {
        "train_samples": int(len(train)), "train_without_actions": int((~has_action[train]).sum()),
        "train_without_actions_malware": int((~has_action[train] & (y[train] == 1)).sum()),
        "train_without_actions_benign": int((~has_action[train] & (y[train] == 0)).sum()),
        "test_samples": int(len(test)), "test_without_actions": int((~has_action[test]).sum()),
        "test_without_actions_malware": int((~has_action[test] & (y[test] == 1)).sum()),
        "coverage_train": action_split(train), "coverage_test": action_split(test),
        "selected_rules": {st: n_action_rules(st) for st in STRATEGIES},
        "baseline_accuracy_test": {tag: float((preds[test][m] == y[test][m]).mean()) if m.any() else None
                                   for tag, m in (("with_actions", has_action[test]), ("without_actions", ~has_action[test]))},
    }

    # explanation composition on the test fold (kept sample edges by relation)
    kept = {r: 0 for r in cfg["explanation"]["sample_relations"]}
    available = {r: 0 for r in cfg["explanation"]["sample_relations"]}
    for i in test:
        for st in stored["test_explanations"][str(int(i))]:
            if st[0] == "Sample":
                kept[st[1]] += 1
        for e in sample_edges.get(int(g.sample_global[i]), ()):
            available[str(rel[e])] += 1

    rec = {"seed": seed, "fold": fold, "model_seed": s, "reproduction_checks": checks,
           "n": {name: int(len(idx)) for name, idx in sets.items()},
           "n_malware": {name: int((y[idx] == 1).sum()) for name, idx in sets.items()},
           "classification": classification, "fidelity": fidelity, "quality": quality, "rsr": rsr, "sensitivity": sens,
           "actions": actions,
           "explanation": {"test_samples_over_budget": int((n_edges[test] > budget).sum()),
                           "test_ties_at_budget_cut": tie_at_cut, "kept_sample_edges": kept,
                           "available_sample_edges": available, "mask": mask_stats,
                           "final_head_training": stored["explainer"]["history"][-1]},
           "seconds": round(time.time() - start, 1)}
    write_json(path, rec)
    return f"done s{seed} f{fold} in {time.time() - start:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    cfg = load_config(ROOT / "config" / "pe_malware.yaml")
    jobs = [(s, f) for s in cfg["run_seeds"] for f in cfg["run_folds"]]
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for msg in pool.imap_unordered(run_job, jobs):
            print(msg, flush=True)
    print(f"finished in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
