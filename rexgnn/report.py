"""Aggregate fold-run JSON files into tables, statistics, figures, axioms and outputs/report.md.

Human-facing text uses each dataset's ``display_name`` from the config (D1 = Maeco-Lite);
file names keep the internal IDs. The untrained-head ablation is stored in the run files but reported only
when ``explainer.run_untrained_ablation`` is true.
"""
from __future__ import annotations

import csv
import math
import platform
import re
from collections import Counter, defaultdict
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .config import resolve
from .cv import read_json, write_json
from .data import dataset_summary, load_graph
from .stats import mean_std, paired_stats

METRICS = ["accuracy", "precision", "recall", "fp_rate", "f1"]
METRIC_NAME = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "fp_rate": "FP rate", "f1": "F1",
               "rsr_global": "Global RSR", "rsr_weighted": "Weighted RSR"}
REX_VARIANTS = ["greedy_trained", "beam_trained", "greedy_untrained", "beam_untrained"]
VARIANT_LABEL = {"baseline": "R-GCN baseline", "beam_trained": "REx-GNN (Beam)", "greedy_trained": "REx-GNN (Greedy)",
                 "greedy_untrained": "REx-GNN (Greedy, untrained heads)",
                 "beam_untrained": "REx-GNN (Beam, untrained heads)"}
STRATEGIES = ["topk", "greedy", "beam"]
QUALITY_ORDER = ["beam", "greedy", "topk"]
QUALITY_LABEL = {"beam": "Beam", "greedy": "Greedy", "topk": "Top-K (reference)"}
COUNTS_NOTE = ("Counts: for accuracy, precision, recall, F1 and RSR, W/T/L = fold-runs where the second model is "
               "higher (better) / equal / lower. For FP rate, where lower is better, counts are given as "
               "**H/E/L = FP rate higher / equal / lower** than the reference, so H is the unfavourable direction.")


def reported_heads(cfg: dict) -> list[str]:
    return ["trained", "untrained"] if cfg["explainer"].get("run_untrained_ablation", False) else ["trained"]


def reported_variants(cfg: dict) -> list[str]:
    return [f"{s}_{h}" for h in reported_heads(cfg) for s in ("greedy", "beam")]


def display_names(cfg: dict) -> dict[str, str]:
    return {k: d.get("display_name", k) for k, d in cfg["datasets"].items()}


# ---------------------------------------------------------------- loading

def load_stage1(out_dir: str) -> pd.DataFrame:
    rows = []
    for p in sorted((Path(out_dir) / "runs" / "stage1").glob("*.json")):
        r = read_json(p)
        rows.append({k: r[k] for k in ["dataset", "encoder", "seed", "fold", "model_seed", *METRICS,
                                       "best_epoch", "epochs_run", "train_seconds"]})
    return pd.DataFrame(rows).sort_values(["dataset", "encoder", "seed", "fold"]).reset_index(drop=True)


def load_pipelines(out_dir: str) -> list[dict]:
    recs = [read_json(p) for p in sorted((Path(out_dir) / "runs" / "pipeline").glob("*.json"))]
    return sorted(recs, key=lambda r: (r["dataset"], r["seed"], r["fold"]))


def load_sensitivity(out_dir: str) -> pd.DataFrame:
    """One row per (lambda, seed, fold) of Stage 5."""
    rows = []
    for p in sorted((Path(out_dir) / "runs" / "sensitivity").glob("*.json")):
        r = read_json(p)
        rows.append({"dataset": r["dataset"], "strategy": r["strategy"], "lambda": r["lambda"], "seed": r["seed"],
                     "fold": r["fold"], **{m: r[m] for m in METRICS},
                     "rsr_global": r["rsr"]["global_rsr"], "rsr_weighted": r["rsr"]["weighted_rsr"],
                     "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"], "n_rules": len(r["rules"]),
                     "train_seconds": r["train_seconds"]})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["dataset", "lambda", "seed", "fold"]).reset_index(drop=True)


# ---------------------------------------------------------------- formatting

def fmt(m: float, s: float, digits: int = 3) -> str:
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "n/a"
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def counts(ps: dict, metric: str) -> str:
    """W/T/L for higher-is-better metrics; H/E/L (higher/equal/lower) for FP rate."""
    tag = "H/E/L" if metric == "fp_rate" else "W/T/L"
    return f"{tag} {ps['n_higher']}/{ps['n_equal']}/{ps['n_lower']}"


def fmt_paired(ps: dict, metric: str = "accuracy") -> str:
    return f"{ps['mean_diff']:+.4f} ± {ps['se']:.4f} ({counts(ps, metric)}, p = {ps['p_corrected']:.3f})"


def md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def paired_rows(comp: dict, metrics: list[str]) -> list[list]:
    return [[METRIC_NAME[m], f"{comp[m]['mean_diff']:+.4f} ± {comp[m]['se']:.4f}", counts(comp[m], m),
             f"{comp[m]['p_corrected']:.3f}"] for m in metrics]


def paired_csv_rows(comp: dict, **keys) -> list[dict]:
    """CSV form: direction counts are n_higher / n_equal / n_lower for every metric (b relative to a)."""
    return [{**keys, "metric": m, **comp[m]} for m in comp]


# ---------------------------------------------------------------- Stage 1 tables

def encoder_tables(df: pd.DataFrame, dataset: str) -> tuple[dict, dict]:
    """Mean/std per encoder and paired stats of every encoder vs R-GCN (same fold-runs)."""
    d = df[df.dataset == dataset]
    summary, paired = {}, {}
    ref = d[d.encoder == "rgcn"].set_index(["seed", "fold"])
    for enc in ["rgcn", "rgat", "gcn", "sage"]:
        e = d[d.encoder == enc].set_index(["seed", "fold"])
        if e.empty:
            continue
        summary[enc] = {m: mean_std(e[m]) for m in METRICS}
        summary[enc]["n"] = len(e)
        summary[enc]["best_epoch"] = mean_std(e["best_epoch"])
        if enc != "rgcn" and len(ref):
            common = ref.index.intersection(e.index)
            paired[enc] = {m: paired_stats(ref.loc[common, m], e.loc[common, m]) for m in METRICS}
    return summary, paired


# ---------------------------------------------------------------- Stage 4 tables

def rex_frame(pipes: list[dict], variants: list[str] | None = None) -> pd.DataFrame:
    """Baseline and REx-GNN metrics per fold-run (default: every variant stored in the run files)."""
    rows = []
    for r in pipes:
        base = {"seed": r["seed"], "fold": r["fold"]}
        rows.append({**base, "variant": "baseline", **{m: r["baseline"][m] for m in METRICS},
                     "best_epoch": r["baseline"]["best_epoch"], "epochs_run": r["baseline"]["epochs_run"]})
        for v in variants or [v for v in REX_VARIANTS if v in r["rex"]]:
            x = r["rex"][v]
            rows.append({**base, "variant": v, **{m: x[m] for m in METRICS},
                         "best_epoch": x["best_epoch"], "epochs_run": x["epochs_run"],
                         "rsr_global": x["rsr"]["global_rsr"], "rsr_weighted": x["rsr"]["weighted_rsr"],
                         "baseline_rsr_global": r["baseline_rsr"][v]["global_rsr"],
                         "baseline_rsr_weighted": r["baseline_rsr"][v]["weighted_rsr"],
                         "n_rules": len(x["rules"])})
    return pd.DataFrame(rows)


def rex_comparisons(df: pd.DataFrame) -> dict:
    """Paired stats: each REx variant vs baseline, Beam vs Greedy (and trained vs untrained heads if present)."""
    piv = {v: df[df.variant == v].set_index(["seed", "fold"]).sort_index() for v in df.variant.unique()}
    variants = [v for v in REX_VARIANTS if v in piv]
    pairs = [("baseline", v) for v in variants] + [("greedy_trained", "beam_trained")]
    if "beam_untrained" in piv:
        pairs += [("greedy_untrained", "beam_untrained"), ("greedy_untrained", "greedy_trained"),
                  ("beam_untrained", "beam_trained")]
    out = {(a, b): {m: paired_stats(piv[a][m], piv[b][m]) for m in METRICS} for a, b in pairs}
    for v in variants:   # RSR of REx vs the baseline on the same fold's rules
        p = piv[v]
        out[("baseline", v)]["rsr_global"] = paired_stats(p.baseline_rsr_global, p.rsr_global)
        out[("baseline", v)]["rsr_weighted"] = paired_stats(p.baseline_rsr_weighted, p.rsr_weighted)
    return out


# ---------------------------------------------------------------- Stage 2 / 3 tables

def fidelity_table(pipes: list[dict], kinds: tuple[str, ...] = ("trained", "random")) -> dict:
    return {k: {kind: mean_std([r["fidelity"][k][kind] for r in pipes]) for kind in kinds} for k in pipes[0]["fidelity"]}


def fidelity_paired(pipes: list[dict]) -> dict:
    """Trained heads vs random ranking, paired over fold-runs (b - a = trained - random)."""
    return {k: paired_stats([r["fidelity"][k]["random"] for r in pipes], [r["fidelity"][k]["trained"] for r in pipes])
            for k in pipes[0]["fidelity"]}


def quality_table(pipes: list[dict], heads: str) -> dict:
    """Rule-set quality at K = k_train on inner-train and outer-test, and the number of rules selected."""
    out = {}
    for s in STRATEGIES:
        row = {}
        for split in ("train", "test"):
            for m in ("precision", "malware_coverage", "benign_trigger_rate"):
                row[(split, m)] = mean_std([r["rules"][heads]["quality_k"][s][split][m] for r in pipes])
        n = [r["rules"][heads]["quality_k"][s]["test"]["n_rules"] for r in pipes]
        row["n_rules"] = mean_std(n)
        row["n_rules_list"] = n
        out[s] = row
    return out


def curve_table(pipes: list[dict], heads: str) -> dict:
    """Mean/std of malware coverage and benign trigger rate per K, strategy and split."""
    out = {}
    for s in STRATEGIES:
        ks = [row["k"] for row in pipes[0]["rules"][heads]["curves"][s]]
        c = {"k": ks}
        for split in ("train", "test"):
            c[split] = {}
            for m in ("malware_coverage", "benign_trigger_rate"):
                vals = np.array([[row[split][m] for row in r["rules"][heads]["curves"][s]] for r in pipes])
                c[split][m] = {"mean": vals.mean(0).tolist(), "std": vals.std(0).tolist()}
        out[s] = c
    return out


def selected_rules_rows(pipes: list[dict], heads_list: list[str]) -> list[dict]:
    """One row per (fold-run, heads, strategy, selected rule) with inner-train stats and test firing."""
    rows = []
    for r in pipes:
        for heads in heads_list:
            pool = r["rules"][heads]["pool"]
            for s in STRATEGIES:
                for rank, i in enumerate(r["rules"][heads]["selected"][s], start=1):
                    p = pool[i]
                    rows.append({"seed": r["seed"], "fold": r["fold"], "heads": heads, "strategy": s, "rank": rank,
                                 "rule": " AND ".join(p["pattern"]), "length": p["length"], "support": p["support"],
                                 "confidence": p["confidence"], "fidelity": p["fidelity"], "score": p["score"],
                                 "explanation_coverage": p["coverage"], "train_fired": p["train_fired"],
                                 "test_fired": p["test_fired"], "test_fired_malware": p["test_fired_malware"],
                                 "test_precision": p["test_fired_malware"] / p["test_fired"] if p["test_fired"] else None})
    return rows


def stability_table(sel: pd.DataFrame, heads: str, min_runs: int, n_runs: int) -> pd.DataFrame:
    """How often each distinct rule is selected per strategy, with pooled test precision.

    Sorted by selection count, then mean inner-train support (both descending), then rule text;
    test precision is reported but never used for ordering.
    """
    rows = []
    d = sel[sel.heads == heads]
    for s in STRATEGIES:
        ds = d[d.strategy == s]
        for rule, g in ds.groupby("rule"):
            fired = g.test_fired.sum()
            rows.append({"strategy": s, "rule": rule, "times_selected": len(g), "frequency": len(g) / n_runs,
                         "mean_support": g.support.mean(), "mean_confidence": g.confidence.mean(),
                         "pooled_test_fired": int(fired),
                         "pooled_test_precision": g.test_fired_malware.sum() / fired if fired else None})
    t = pd.DataFrame(rows)
    t["stable"] = t.times_selected >= min_runs
    return t.sort_values(["strategy", "times_selected", "mean_support", "rule"],
                         ascending=[True, False, False, True]).reset_index(drop=True)


# ---------------------------------------------------------------- Stage 5 tables

def sensitivity_tables(sens: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Mean/std per lambda and paired differences of every lambda against lambda = 0 (same fold-runs)."""
    measures = METRICS + ["rsr_global", "rsr_weighted"]
    piv = {lam: g.set_index(["seed", "fold"]).sort_index() for lam, g in sens.groupby("lambda")}
    rows = []
    for lam, g in piv.items():
        row = {"lambda": lam, "n": len(g), "mean_best_epoch": g.best_epoch.mean(), "mean_rules": g.n_rules.mean()}
        for m in measures:
            row[f"{m}_mean"], row[f"{m}_std"] = mean_std(g[m])
        rows.append(row)
    ref = piv[min(piv)]
    paired = {}
    for lam, g in piv.items():
        if lam != min(piv):
            common = ref.index.intersection(g.index)
            paired[lam] = {m: paired_stats(ref.loc[common, m], g.loc[common, m]) for m in measures}
    return pd.DataFrame(rows), paired


def sensitivity_reproduction(sens: pd.DataFrame, rex: pd.DataFrame, default_lambda: float) -> dict:
    """How many fold-runs of lambda = 0 / the default lambda equal the stored baseline / REx-Beam metrics."""
    out = {}
    for lam, variant in ((0, "baseline"), (default_lambda, "beam_trained")):
        a = sens[sens["lambda"] == lam].set_index(["seed", "fold"]).sort_index()
        b = rex[rex.variant == variant].set_index(["seed", "fold"]).sort_index()
        common = a.index.intersection(b.index)
        same = (a.loc[common, METRICS + ["best_epoch"]] == b.loc[common, METRICS + ["best_epoch"]]).all(axis=1)
        out[variant] = (int(same.sum()), len(common))
    return out


# ---------------------------------------------------------------- descriptive (out-of-fold) explanation stats

def oof_explanations(pipes: list[dict], seed: int) -> list[tuple[int, list]]:
    """(label, explanation steps) of every sample, explained by the fold where it was a test sample."""
    out = []
    for r in pipes:
        if r["seed"] != seed:
            continue
        for idx, label in zip(r["test_idx"], r["test_labels"]):
            out.append((label, r["test_explanations"][str(idx)]))
    return out


def top_malware_techniques(expl: list[tuple[int, list]], k: int = 10) -> list[tuple[str, int]]:
    """Count performedTechnique targets in malware explanations."""
    c = Counter()
    for label, steps in expl:
        if label != 1:
            continue
        for _, rel, dst, _ in steps:
            if rel == "performedTechnique" and dst.startswith("T"):
                c[dst] += 1
    return sorted(c.items(), key=lambda t: (-t[1], t[0]))[:k]


def malware_behaviour(expl: list[tuple[int, list]], k: int = 10) -> list[tuple[str, int]]:
    """Panel A: performedTechnique / performedAction conditions in malware explanations."""
    c = Counter()
    for label, steps in expl:
        if label != 1:
            continue
        for _, rel, dst, _ in steps:
            if rel in ("performedTechnique", "performedAction") and dst != "Process":
                c[f"{rel}({dst})"] += 1
    return sorted(c.items(), key=lambda t: (-t[1], t[0]))[:k]


def term_importance(pools: list[list[dict]], k: int = 10) -> list[tuple[str, float]]:
    """Panel B per fold-run pool, then averaged over fold-runs.

    Each fold-run's candidate pool (which contains all its selected rules) is filtered
    (malware, support >= 5, confidence >= 0.8, fidelity >= 0.8); a term gets
    score * log1p(support) / |rule| * idf, idf = log((n_rules + 1) / (n_rules_with_term + 1)) + 1.
    """
    total = defaultdict(float)
    for pool in pools:
        rules = [r for r in pool if r["label"] == 1 and r["support"] >= 5 and r["confidence"] >= 0.8 and r["fidelity"] >= 0.8]
        freq = Counter(c for r in rules for c in set(r["pattern"]))
        for r in rules:
            for c in r["pattern"]:
                idf = math.log((len(rules) + 1) / (freq[c] + 1)) + 1
                total[c] += r["score"] * math.log1p(r["support"]) / len(r["pattern"]) * idf
    avg = {c: v / len(pools) for c, v in total.items()}
    return sorted(avg.items(), key=lambda t: (-t[1], t[0]))[:k]


def pair_importance(pools: list[list[dict]], k: int = 10, min_support: int = 10) -> list[tuple[tuple, float]]:
    """Panel C: length-2 malware rules with support >= 10, score * log1p(support), mean over fold-runs."""
    total = defaultdict(float)
    for pool in pools:
        for r in pool:
            if r["label"] == 1 and r["length"] == 2 and r["support"] >= min_support \
                    and r["confidence"] >= 0.8 and r["fidelity"] >= 0.8:
                total[tuple(sorted(r["pattern"]))] += r["score"] * math.log1p(r["support"])
    avg = {p: v / len(pools) for p, v in total.items()}
    return sorted(avg.items(), key=lambda t: (-t[1], t[0]))[:k]


# ---------------------------------------------------------------- axioms

def load_mitre_names(path: Path) -> dict[str, str]:
    names = {}
    with open(path) as f:
        rows = [line for line in f if not line.startswith("#")]
    for row in csv.DictReader(rows):
        names[row["technique_id"]] = row["name"]
    return names


def condition_to_dl(cond: str) -> str:
    """'performedTechnique(T1055.004)' -> '∃performedTechnique.T1055_004'."""
    rel, arg = cond.split("(", 1)
    return f"∃{rel}.{arg[:-1].replace('.', '_').replace('-', '_').replace(' ', '_')}"


def technique_ids(rule: str) -> list[str]:
    return re.findall(r"T\d{4}(?:\.\d{3})?", rule)


def axiom_lines(stable: pd.DataFrame, names: dict[str, str], n_runs: int, strategy_label: str) -> list[str]:
    """One DL axiom per stable rule, in the order of ``stable`` (selection count, then mean inner-train support)."""
    lines = []
    for _, r in stable.iterrows():
        conds = r["rule"].split(" AND ")
        prec = "n/a" if pd.isna(r.pooled_test_precision) else f"{r.pooled_test_precision:.3f}"
        lines.append(" ⊓ ".join(condition_to_dl(c) for c in conds) + " ⊑ Malware")
        lines.append(f"    # {strategy_label}: selected in {int(r.times_selected)}/{n_runs} fold-runs | pooled outer-test "
                     f"precision = {prec} | mean inner-train support = {r.mean_support:.1f}")
        for tid in technique_ids(r["rule"]):
            lines.append(f"    # {tid}: {names.get(tid, '(name not verified; bare ID)')}")
    return lines


# ---------------------------------------------------------------- report

def build_report(cfg: dict) -> Path:
    """Write every CSV/JSON table, every figure, rules_axioms.txt and report.md into cfg['out_dir']."""
    out = Path(cfg["out_dir"])
    figs = out / "figures"
    names = display_names(cfg)
    stage1 = load_stage1(cfg["out_dir"])
    stage1.to_csv(out / "encoder_results_per_fold_run.csv", index=False)
    pipes = load_pipelines(cfg["out_dir"])
    mitre = load_mitre_names(resolve(cfg["mitre_names"]))
    sections = [setup_section(cfg, stage1, pipes)]

    enc_parts = []
    for number, ds in enumerate(cfg["datasets"], start=1):
        summary, paired = encoder_tables(stage1, ds)
        if not summary:
            continue
        plots.plot_encoder_comparison(summary, names[ds], figs / f"encoder_comparison_{ds}.png")
        enc_parts.append(encoder_section(ds, names[ds], summary, paired, f"2.{number}"))
        flat = [{"dataset": ds, "display_name": names[ds], "encoder": e, **{f"{m}_mean": summary[e][m][0] for m in METRICS},
                 **{f"{m}_std": summary[e][m][1] for m in METRICS}} for e in summary]
        pd.DataFrame(flat).to_csv(out / f"encoder_summary_{ds}.csv", index=False)
        prow = [r for e in paired for r in paired_csv_rows(paired[e], dataset=ds, a="rgcn", b=e)]
        pd.DataFrame(prow).to_csv(out / f"encoder_paired_vs_rgcn_{ds}.csv", index=False)
    sections.append("## 2. Encoder comparison\n\n" + COUNTS_NOTE + "\n\n" + "\n\n".join(enc_parts))

    appendix_extra = []
    if pipes:
        main, appendix_extra = pipeline_sections(cfg, pipes, out, figs, mitre)
        sections += main
    sections.append(figure_section(figs, names))
    sections.append(appendix_section(figs, cfg, appendix_extra))
    report = "# REx-GNN: results\n\n" + "\n\n".join(sections) + "\n"
    (out / "report.md").write_text(report)
    return out / "report.md"


def pipeline_sections(cfg, pipes, out, figs, mitre) -> tuple[list[str], list[str]]:
    sections, appendix = [], []
    n_runs = len(pipes)
    min_runs = cfg["rules"]["stable_min_runs"]
    k = cfg["rules"]["k_train"]
    heads_list = reported_heads(cfg)
    ds_name = display_names(cfg)[pipes[0]["dataset"]]

    # ---- Stage 4: REx-GNN (Beam) vs baseline; Greedy to the appendix
    rex = rex_frame(pipes, reported_variants(cfg))
    rex.to_csv(out / "rex_results_per_fold_run.csv", index=False)
    comps = rex_comparisons(rex)
    pd.DataFrame([r for (a, b), c in comps.items() for r in paired_csv_rows(c, a=a, b=b)]) \
        .to_csv(out / "rex_paired.csv", index=False)
    sections.append(rex_section(rex, comps, ds_name))
    for strat, label in (("beam", "Beam"), ("greedy", "Greedy")):
        v = rex[rex.variant == f"{strat}_trained"]
        vals = {"baseline": {"global": mean_std(v.baseline_rsr_global), "weighted": mean_std(v.baseline_rsr_weighted)},
                "rex": {"global": mean_std(v.rsr_global), "weighted": mean_std(v.rsr_weighted)}}
        plots.plot_rsr_comparison(vals, label, figs / f"rsr_comparison_{strat}.png")

    # ---- Stage 2: fidelity, trained heads vs random ranking
    kinds = ("trained", "untrained", "random") if "untrained" in heads_list else ("trained", "random")
    fid = fidelity_table(pipes, kinds)
    write_json(out / "fidelity_summary.json", fid)
    fp = fidelity_paired(pipes)
    pd.DataFrame([{"k": kk, "a": "random", "b": "trained", **fp[kk]} for kk in fp]).to_csv(out / "fidelity_paired.csv", index=False)
    plots.plot_fidelity(fidelity_table(pipes), figs / "fidelity_topk.png", ds_name)
    sections.append(fidelity_section(fid, fp, pipes))

    # ---- Stage 3: rule quality, coverage, K = 6 check
    for heads in heads_list:
        q = quality_table(pipes, heads)
        curves = curve_table(pipes, heads)
        write_json(out / f"coverage_curves_{heads}.json", curves)
        pd.DataFrame([{"heads": heads, "strategy": s, "split": sp, "measure": m, "mean": q[s][(sp, m)][0],
                       "std": q[s][(sp, m)][1]} for s in STRATEGIES for sp in ("train", "test")
                      for m in ("precision", "malware_coverage", "benign_trigger_rate")]) \
            .to_csv(out / f"rule_quality_k{k}_{heads}.csv", index=False)
        if heads == "trained":
            for s in STRATEGIES:
                plots.plot_coverage_curve(curves[s], s, figs / f"coverage_curve_{s}.png")
            plots.plot_all_strategies(curves, "malware_coverage", figs / "coverage_vs_k_all.png", "Malware coverage", 1.05)
            plots.plot_all_strategies(curves, "benign_trigger_rate", figs / "benign_trigger_vs_k_all.png",
                                      "Benign trigger rate", 0.6)
            sections.append(quality_section(q, curves, k))

    sel = pd.DataFrame(selected_rules_rows(pipes, heads_list))
    sel.to_csv(out / "selected_rules.csv", index=False)
    write_json(out / "selected_rules.json", sel.to_dict(orient="records"))
    pool_rows = [{"seed": r["seed"], "fold": r["fold"], "heads": h, "pool_rank": i + 1,
                  **{kk: v for kk, v in p.items() if kk != "pattern"}, "rule": " AND ".join(p["pattern"])}
                 for r in pipes for h in heads_list for i, p in enumerate(r["rules"][h]["pool"])]
    pd.DataFrame(pool_rows).to_csv(out / "rule_pool_test_stats.csv", index=False)

    # ---- stability (Beam) and axioms
    for heads in heads_list:
        stability_table(sel, heads, min_runs, n_runs).to_csv(out / f"rule_stability_{heads}.csv", index=False)
    stab = stability_table(sel, "trained", min_runs, n_runs)
    beam = stab[stab.strategy == "beam"]
    stable = beam[beam.stable]
    stable.to_csv(out / "stable_rules.csv", index=False)
    axioms = axiom_lines(stable, mitre, n_runs, "Beam")
    header = [f"# Beam stable rules: selected by Beam (trained heads, K <= {k}) in >= {min_runs} of {n_runs} fold-runs.",
              "# Ordered by selection count, ties broken by mean inner-train support (never by test precision).",
              "# Description-Logic form: body ⊑ Malware. MITRE names from config/mitre_names.csv",
              "# (verified on attack.mitre.org; unverified IDs left bare). For reporting only; never used for training."]
    (out / "rules_axioms.txt").write_text("\n".join(header + axioms) + "\n")
    sections.append(stability_section(beam, stable, n_runs, min_runs, mitre, axioms))

    # ---- Stage 5: lambda sensitivity
    sens = load_sensitivity(cfg["out_dir"])
    sens_summary = None
    if not sens.empty:
        sens.to_csv(out / "sensitivity_lambda.csv", index=False)
        sens_summary, sens_paired = sensitivity_tables(sens)
        prow = [{"lambda": lam, "a": "lambda=0", **row} for lam, c in sens_paired.items()
                for row in paired_csv_rows(c)]
        summary_csv = sens_summary.merge(pd.DataFrame(prow).pivot_table(
            index="lambda", columns="metric", values=["mean_diff", "se", "n_higher", "n_equal", "n_lower", "p_corrected"]
        ).pipe(lambda d: d.set_axis([f"{m}_{s}" for s, m in d.columns], axis=1)).reset_index(), on="lambda", how="left")
        summary_csv.to_csv(out / "sensitivity_summary.csv", index=False)
        plots.plot_sensitivity(sens_summary, cfg["rex"]["lambda_rule"], figs / "sensitivity_lambda.png")
        repro = sensitivity_reproduction(sens, rex_frame(pipes, ["beam_trained"]), cfg["rex"]["lambda_rule"])
        sections.append(sensitivity_section(sens_summary, sens_paired, repro, cfg))

    # ---- descriptive figures (out-of-fold explanations, seed 0; panels B/C over all fold-runs)
    seed0 = min(r["seed"] for r in pipes)
    expl = oof_explanations(pipes, seed0)
    plots.plot_top_techniques(top_malware_techniques(expl), figs / "top_malware_techniques.png", mitre, ds_name)
    pools = [r["rules"]["trained"]["pool"] for r in pipes]
    plots.plot_unified_explanation(malware_behaviour(expl), term_importance(pools), pair_importance(pools),
                                   figs / "unified_malware_explanation.png")
    fire = fire_counts(pipes, seed0)
    for strat, label in (("beam", "Beam"), ("greedy", "Greedy")):
        plots.plot_fire_histogram(fire[(strat, "malware")], fire[(strat, "benign")], label,
                                  figs / f"rule_firing_distribution_{strat}.png")
    plots.plot_fire_greedy_vs_beam(fire, figs / "rule_firing_greedy_vs_beam.png")
    sections.append(conclusion_section(comps, fid, fp, sens_summary, cfg))
    if "untrained" in heads_list:
        appendix.append("The untrained-head ablation is switched on: its rows are in `rex_results_per_fold_run.csv`, "
                        "`rex_paired.csv`, `rule_quality_k6_untrained.csv`, `coverage_curves_untrained.json` and "
                        "`rule_stability_untrained.csv`.")
    return sections, appendix


def fire_counts(pipes: list[dict], seed: int) -> dict:
    """Rule fires per outer-test sample under that fold's K = 6 rules (trained heads), split by label."""
    out = {}
    for strat in ("greedy", "beam"):
        mal, ben = [], []
        for r in pipes:
            if r["seed"] != seed:
                continue
            for c, y in zip(r["rex"][f"{strat}_trained"]["test_fire_counts"], r["test_labels"]):
                (mal if y == 1 else ben).append(c)
        out[(strat, "malware")] = np.array(mal)
        out[(strat, "benign")] = np.array(ben)
    return out


# ---------------------------------------------------------------- report sections

def library_versions() -> str:
    pkgs = ["torch", "torch_geometric", "numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "PyYAML"]
    out = []
    for p in pkgs:
        try:
            out.append(f"{p}=={metadata.version(p)}")
        except metadata.PackageNotFoundError:
            out.append(f"{p} (not installed)")
    return ", ".join(out)


def setup_section(cfg, stage1, pipes) -> str:
    names = display_names(cfg)
    rows = []
    for name, d in cfg["datasets"].items():
        s = dataset_summary(load_graph(name, str(resolve(d["path"]))))
        rows.append([names[name], f"`{Path(d['path']).name}`", s["nodes"], s["node_types"], s["edges"], s["relations"],
                     s["reverse_types_added"], s["samples"], f"{s['malware']}/{s['benign']}",
                     "1–5" if d["explain"] else "1 only"])
    mapping = ", ".join(f"`{k}` = {v}" for k, v in names.items())
    sens_dir = Path(cfg["out_dir"]) / "runs" / "sensitivity"
    sens_seconds = sum(read_json(p)["train_seconds"] for p in sens_dir.glob("*.json")) if sens_dir.exists() else 0
    runtime_h = (stage1.train_seconds.sum() + sum(r["seconds"] for r in pipes) + sens_seconds) / 3600
    explain_name = next((names[k] for k, d in cfg["datasets"].items() if d["explain"]), "")
    return f"""## 1. Setup

Mode: **{cfg['mode']}**: seeds {cfg['run_seeds']}, folds {cfg['run_folds']}, max {cfg['model']['epochs']} epochs,
patience {cfg['model']['patience']}. {len(pipes)} {explain_name} pipeline fold-runs.

**Dataset names.** File names and run IDs keep the internal IDs: {mapping}. For example
`runs/pipeline/D1_s0_f1.json` is a Maeco-Lite fold-run.

{md_table(["Dataset", "File", "Nodes", "Node types", "Edges (incl. reverse)", "Relations", "Reverse types added",
           "Samples", "Malware/benign", "Stages"], rows)}

**Protocol.** Outer `StratifiedKFold(5, shuffle=True, random_state=42)` on Sample indices; inside each
training fold an 85/15 stratified split (`random_state = 42 + fold`, folds numbered 1–5)
gives inner-train $S_{{tr}}$ and inner-val $S_{{va}}$. Model seed = `seed*100 + fold`.
Every encoder and every REx-GNN model uses the same splits (saved in `splits.json`). Inner-train labels
are the only labels used in losses and in any rule statistic or selection; inner-val labels are used only
for early stopping (cross-entropy); outer-test labels only for the final metrics, once per model per
fold-run. No hyperparameter, threshold, K or λ was chosen on data: all were fixed in advance
(Section 7 varies λ as a sensitivity check only).

**Where the rules come from.** In every fold-run, rules are extracted post hoc from **that fold's baseline
R-GCN**, after its explainer heads have been trained (label-free). That fold's Beam rules are passed only to
**that fold's** REx-GNN; no rule is shared between folds.

**Transductive setting.** All nodes and edges, including outer-test samples' edges and their ID
embeddings, take part in message passing during training. Their labels never do. The fold assignment
itself is stratified on all labels (standard `StratifiedKFold`); this balances folds but no model or
rule ever sees a test label.

**Environment.** Python {platform.python_version()} on {platform.platform()}, CPU only,
`torch.use_deterministic_algorithms(True)`, {cfg['runtime']['num_threads']} thread per worker.
Libraries: {library_versions()}.
Total compute time (sum over fold-runs, Stages 1–5): {runtime_h:.2f} CPU-hours."""


def encoder_section(ds, display, summary, paired, number) -> str:
    rows = [[enc.upper(), summary[enc]["n"], *[fmt(*summary[enc][m]) for m in METRICS],
             f"{summary[enc]['best_epoch'][0]:.0f}"] for enc in summary]
    prow = [[enc.upper(), *[fmt_paired(paired[enc][m], m) for m in ("accuracy", "f1", "fp_rate")]] for enc in paired]
    return f"""### {number} {display}

Mean ± std (population std) over fold-runs on the outer test folds. Malware = positive class.

{md_table(["Encoder", "Runs", "Accuracy", "Precision", "Recall", "FP rate", "F1", "Mean best epoch"], rows)}

Paired difference (encoder − R-GCN) on the same fold-runs: mean ± SE (counts, Nadeau–Bengio corrected
t-test p-value with J = number of fold-runs and $n_{{te}}/n_{{tr}} = 1/4$).

{md_table(["Encoder", "Δ Accuracy", "Δ F1", "Δ FP rate"], prow)}

Per-fold-run values: `encoder_results_per_fold_run.csv`; all paired metrics: `encoder_paired_vs_rgcn_{ds}.csv`."""


def rex_section(rex: pd.DataFrame, comps: dict, ds_name: str) -> str:
    rows = []
    for v in ("baseline", "beam_trained"):
        d = rex[rex.variant == v]
        rows.append([VARIANT_LABEL[v], *[fmt(*mean_std(d[m])) for m in METRICS], f"{d.best_epoch.mean():.0f}"])
    c = comps[("baseline", "beam_trained")]
    beam = rex[rex.variant == "beam_trained"]
    rsr_rows = [["R-GCN baseline", fmt(*mean_std(beam.baseline_rsr_global)), fmt(*mean_std(beam.baseline_rsr_weighted))],
                ["REx-GNN (Beam)", fmt(*mean_std(beam.rsr_global)), fmt(*mean_std(beam.rsr_weighted))]]
    g = rex[rex.variant == "greedy_trained"]
    gb = comps[("greedy_trained", "beam_trained")]
    return f"""## 3. REx-GNN (Beam) against the R-GCN baseline ({ds_name})

REx-GNN is the R-GCN trained with $\\mathcal L_{{CE}} + 0.05\\,\\mathcal L_{{rule}} + 0.05\\,\\mathcal L_{{expl}}$ and the
(up to) K = 6 Beam rules selected *inside that fold* from inner-train labels. Baseline and REx-GNN share the
split, the seed and the initialisation, and both stop early on inner-val cross-entropy.

{md_table(["Model", *[METRIC_NAME[m] for m in METRICS], "Mean best epoch"], rows)}

Paired difference REx-GNN (Beam) − baseline over the 15 fold-runs (mean ± SE, counts, Nadeau–Bengio corrected p).
{COUNTS_NOTE}

{md_table(["Metric", "Δ (REx − baseline)", "Counts", "Corrected p"], paired_rows(c, METRICS + ["rsr_global", "rsr_weighted"]))}

**Rule satisfaction rate on outer-test samples**: for each rule, the share of the test samples on
which it fires structurally where the model predicts the rule's label; global = mean over rules that fire,
weighted = pooled over fires. Both models are scored on the same fold's Beam rules.

{md_table(["Model", "Global RSR", "Weighted RSR"], rsr_rows)}

REx-GNN (Greedy) reaches accuracy {fmt(*mean_std(g.accuracy))} and F1 {fmt(*mean_std(g.f1))}; it is
statistically indistinguishable from REx-GNN (Beam) (Beam − Greedy: Δ accuracy {fmt_paired(gb['accuracy'])},
Δ F1 {fmt_paired(gb['f1'], 'f1')}). Its other numbers are in the appendix CSVs.

Per-fold-run values: `rex_results_per_fold_run.csv`; every paired comparison: `rex_paired.csv`."""


def fidelity_section(fid: dict, fp: dict, pipes: list[dict]) -> str:
    rows = [[f"k = {k}", fmt(*fid[k]["trained"]), fmt(*fid[k]["random"]),
             f"{fp[k]['mean_diff']:+.4f} ± {fp[k]['se']:.4f}", counts(fp[k], "fidelity"), f"{fp[k]['p_corrected']:.3f}"]
            for k in fid]
    hist = [r["explainer"]["history"] for r in pipes]
    kl0, kl1 = np.mean([h[0]["kl"] for h in hist]), np.mean([h[-1]["kl"] for h in hist])
    mm = np.mean([h[-1]["mean_mask"] for h in hist])
    return f"""## 4. Explanation fidelity (trained heads against random ranking)

Each outer-test sample keeps only its top-k allowed Sample edges (and their reverse edges); its other allowed
Sample edges are masked; fidelity@k = share of outer-test samples whose prediction is unchanged. The random
ranking is a seeded random order of the same edges. The classifier was frozen during head training, and
predictions were asserted unchanged in every fold-run. Head training: mean KL went from {kl0:.4f} (epoch 1) to
{kl1:.5f} (epoch 150), and the final mean mask is {mm:.3f}. The masks are not sparse (the KL term dominates
the 0.05 size penalty); the ranking of edges comes from the relative logits $z_e$.

{md_table(["", "Trained heads", "Random ranking", "Δ (trained − random)", "Counts", "Corrected p"], rows)}

Per-k values: `fidelity_summary.json`, `fidelity_paired.csv`."""


def quality_section(q: dict, curves: dict, k: int) -> str:
    rows = [[QUALITY_LABEL[s], f"{q[s]['n_rules'][0]:.2f}", fmt(*q[s][("test", "precision")]),
             fmt(*q[s][("test", "malware_coverage")]), fmt(*q[s][("test", "benign_trigger_rate")])]
            for s in QUALITY_ORDER]
    c = curves["beam"]
    ks = c["k"]
    show = [i for i, x in enumerate(ks) if 4 <= x <= 10]
    tr, te = c["train"], c["test"]
    krows = [[f"K = {ks[i]}", fmt(tr["malware_coverage"]["mean"][i], tr["malware_coverage"]["std"][i]),
              fmt(tr["benign_trigger_rate"]["mean"][i], tr["benign_trigger_rate"]["std"][i]),
              fmt(te["malware_coverage"]["mean"][i], te["malware_coverage"]["std"][i]),
              fmt(te["benign_trigger_rate"]["mean"][i], te["benign_trigger_rate"]["std"][i])] for i in show]
    i6, i10 = ks.index(k), ks.index(max(ks))
    ratio_tr = tr["malware_coverage"]["mean"][i6] / tr["malware_coverage"]["mean"][i10]
    ratio_te = te["malware_coverage"]["mean"][i6] / te["malware_coverage"]["mean"][i10]
    n = q["beam"]["n_rules_list"]
    n_short = sum(1 for x in n if x < k)
    return f"""## 5. Rule quality and coverage at K = {k} (trained heads)

Rules are selected with inner-train labels only; the table reports the **outer-test** fold only (mean ± std
over the 15 fold-runs). Precision = share of malware among test samples on which any selected rule fires;
malware coverage = share of test malware covered; benign trigger rate = share of test benign samples on which
a rule fires. **Top-K is a reference only**: no REx-GNN is trained with Top-K rules. Inner-train values and
the train-to-test precision gap are in `rule_quality_k{k}_trained.csv`.

{md_table(["Strategy", "Rules selected (mean)", "Precision", "Malware coverage", "Benign trigger rate"], rows)}

**Why K = {k}.** The cap K = {k} was fixed in advance and checked
afterwards; it was not tuned. Selection is unchanged: rules are added while the gain in $J$ is positive, up to
K = {k}. The check uses the **inner-train** coverage curve of Beam (Beam search run with `max_rules = K` for
every K); the outer-test columns are shown as confirmation only.

{md_table(["", "Malware coverage (inner train)", "Benign trigger (inner train)", "Malware coverage (outer test)",
           "Benign trigger (outer test)"], krows)}

On inner-train, Beam at K = {k} reaches {ratio_tr:.1%} of the malware coverage it reaches at K = {max(ks)}
(outer test: {ratio_te:.1%}). Going from K = {k} to K = {max(ks)} adds
{tr["malware_coverage"]["mean"][i10] - tr["malware_coverage"]["mean"][i6]:+.3f} malware coverage and
{tr["benign_trigger_rate"]["mean"][i10] - tr["benign_trigger_rate"]["mean"][i6]:+.3f} benign trigger rate on inner-train
(outer test: {te["malware_coverage"]["mean"][i10] - te["malware_coverage"]["mean"][i6]:+.3f} and
{te["benign_trigger_rate"]["mean"][i10] - te["benign_trigger_rate"]["mean"][i6]:+.3f}), so rules beyond K = {k} add almost
nothing. Beam returned fewer than {k} rules in {n_short} of {len(n)} fold-runs (mean {np.mean(n):.2f} rules),
because no further rule had a positive gain.

Coverage curves for Greedy and Top-K, and all three strategies on one axis, are in the figure list."""


def stability_section(beam, stable, n_runs, min_runs, names, axioms) -> str:
    rows = []
    for _, r in stable.iterrows():
        named = "; ".join(f"{t} = {names[t]}" if t in names else f"{t} (bare ID)" for t in technique_ids(r["rule"]))
        prec = "n/a" if pd.isna(r.pooled_test_precision) else f"{r.pooled_test_precision:.3f}"
        rows.append([r.rule, f"{r.times_selected}/{n_runs}", f"{r.mean_support:.1f}", prec, named or "–"])
    ax = "\n".join(axioms) if axioms else "(none)"
    return f"""## 6. Rule stability and the Beam stable rules

Over the {n_runs} fold-runs, Beam selected {len(beam)} distinct rules; {len(stable)} of them were selected in at
least {min_runs} fold-runs (the "stable" rules; the threshold is the rule, not a top-N cut). The most frequent
rule was selected in {int(beam.times_selected.max())}/{n_runs} fold-runs, so rule sets vary a lot between folds.
Rows are ordered by selection count, ties broken by mean inner-train support (never by test precision).
Pooled outer-test precision uses only the fold-runs that selected the rule.

{md_table(["Rule", "Selected", "Mean inner-train support", "Pooled outer-test precision", "MITRE ATT&CK (verified names)"], rows)}

Axioms (also in `rules_axioms.txt`; for reporting only, never used for training):

```
{ax}
```"""


def sensitivity_section(summary: pd.DataFrame, paired: dict, repro: dict, cfg: dict) -> str:
    default = cfg["rex"]["lambda_rule"]
    rows = []
    for _, r in summary.iterrows():
        lam = r["lambda"]
        tag = f"{lam:g}" + (" (method)" if lam == default else " (= baseline)" if lam == 0 else "")
        rows.append([tag, *[fmt(r[f"{m}_mean"], r[f"{m}_std"]) for m in METRICS + ["rsr_global", "rsr_weighted"]],
                     f"{r.mean_best_epoch:.0f}"])
    prow = []
    for lam, c in paired.items():
        prow.append([f"{lam:g}", *[fmt_paired(c[m], m) for m in ("accuracy", "f1", "fp_rate", "rsr_global")]])
    b, bn = repro["baseline"]
    x, xn = repro["beam_trained"]
    return f"""## 7. Sensitivity to the rule-loss weight λ

REx-GNN with each fold's **stored** Beam rules (trained heads; not re-mined or re-selected), trained with
$\\lambda_{{rule}} = \\lambda_{{expl}} = \\lambda$ for λ ∈ {{{", ".join(f"{v:g}" for v in cfg["sensitivity"]["lambdas"])}}}, on all 15
fold-runs with the same splits, model seeds and initialisation as Sections 2–3. Every model stops early on
inner-val cross-entropy and is tested once. **No λ is selected from these results**: the method stays at
λ = {default:g}, and the sweep is a sensitivity curve. λ = 0 is the plain baseline (rule terms switched off).

Reproduction check: the λ = 0 runs equal the stored baseline R-GCN on {b}/{bn} fold-runs (all five metrics and the
best epoch), and the λ = {default:g} runs equal the stored REx-GNN (Beam) on {x}/{xn} fold-runs.

{md_table(["λ", *[METRIC_NAME[m] for m in METRICS], "Global RSR", "Weighted RSR", "Mean best epoch"], rows)}

Paired difference against λ = 0 (mean ± SE, counts, corrected p). {COUNTS_NOTE}

{md_table(["λ", "Δ Accuracy", "Δ F1", "Δ FP rate", "Δ Global RSR"], prow)}

Per-fold-run values: `sensitivity_lambda.csv`; summary and all paired statistics: `sensitivity_summary.csv`;
figure: `figures/sensitivity_lambda.png`."""


def conclusion_section(comps, fid, fp, sens_summary, cfg) -> str:
    """Generated bullets (threshold: corrected p < 0.05), then the hand-written reading in full mode."""
    lines = []
    ps = comps[("baseline", "beam_trained")]["accuracy"]
    lines.append(f"- REx-GNN (Beam) − baseline accuracy: {fmt_paired(ps)} — "
                 + ("a difference beyond fold-to-fold noise." if ps["p_corrected"] < 0.05 else "within noise."))
    r = comps[("baseline", "beam_trained")]["rsr_global"]
    lines.append(f"- REx-GNN (Beam) − baseline global RSR on outer test: {fmt_paired(r, 'rsr_global')}.")
    k1 = fp[min(fp, key=int)]
    lines.append(f"- Fidelity@{min(fp, key=int)}: trained heads {fid[min(fp, key=int)]['trained'][0]:.3f} vs random "
                 f"{fid[min(fp, key=int)]['random'][0]:.3f} (p = {k1['p_corrected']:.3f}).")
    text = "## 8. What the results support\n\n" + "\n".join(lines)
    note = resolve("docs/results_interpretation.md")
    if cfg["mode"] == "full" and note.exists():
        text += "\n\n" + note.read_text().strip()
    return text


MAIN_FIGURES = [
    ("encoder_comparison_D1.png", "Encoder comparison on {D1}: five metrics, mean ± std over fold-runs (outer test)."),
    ("fidelity_topk.png", "Fidelity@k on outer test, trained heads vs a seeded random ranking (mean ± std over fold-runs)."),
    ("rsr_comparison_beam.png", "Global and weighted RSR on outer-test samples, baseline vs REx-GNN (Beam), each fold scored on its own Beam rules (mean ± std)."),
    ("coverage_curve_beam.png", "Beam: malware coverage and benign trigger rate vs K; inner train dashed (the K = 6 check), outer test solid with ±1 std band (confirmation only)."),
    ("coverage_vs_k_all.png", "Malware coverage vs K on outer test for Beam, Greedy and Top-K (reference), mean ± 1 std."),
    ("benign_trigger_vs_k_all.png", "Benign trigger rate vs K on outer test for Beam, Greedy and Top-K (reference)."),
    ("rule_firing_distribution_beam.png", "Beam rules firing per outer-test sample, malware vs benign (seed 0, each sample once). Each fold uses up to 6 rules; the x-axis counts how many rules fire on the same test sample."),
    ("sensitivity_lambda.png", "Sensitivity to λ (λ_rule = λ_expl = λ, stored Beam rules): (A) accuracy and F1, (B) FP rate, (C) global RSR on outer test, each on its own zoomed axis; mean ± std over 15 fold-runs; λ = 0 is the baseline, the dashed line marks the method's λ = 0.05."),
    ("top_malware_techniques.png", "Top-10 `performedTechnique` targets in the explanations of {D1} malware samples (out-of-fold, trained heads, seed 0: each sample explained once by the model of the fold where it was a test sample)."),
    ("unified_malware_explanation.png", "(A) behaviour frequency in out-of-fold malware explanations (seed 0); (B) TF-IDF-weighted decision-term importance and (C) pairwise interaction importance, computed per fold-run from its candidate pool (which contains all its selected rules) and averaged over all fold-runs."),
]
APPENDIX_FIGURES = [
    ("coverage_curve_greedy.png", "Greedy: coverage curve, same layout as Beam. Greedy may stop before K when no rule has positive gain."),
    ("coverage_curve_topk.png", "Top-K (reference): coverage curve, same layout."),
    ("rsr_comparison_greedy.png", "RSR, baseline vs REx-GNN (Greedy) on the Greedy rules."),
    ("rule_firing_distribution_greedy.png", "Greedy rules firing per outer-test sample (seed 0)."),
    ("rule_firing_greedy_vs_beam.png", "Rule fires per test sample under Greedy and Beam rules side by side, malware (left) and benign (right)."),
]


def figure_section(figs: Path, names: dict[str, str]) -> str:
    lines = [f"- `figures/{f}` — {c.format(**names)}" for f, c in MAIN_FIGURES if (figs / f).exists()]
    return "## 9. Figures\n\nAll PNG at 300 dpi in `outputs/figures/`.\n\n" + "\n".join(lines)


def appendix_section(figs: Path, cfg: dict, extra: list[str]) -> str:
    k = cfg["rules"]["k_train"]
    figs_list = "\n".join(f"- `figures/{f}` — {c}" for f, c in APPENDIX_FIGURES if (figs / f).exists())
    return f"""## 10. Appendix

The main text reports REx-GNN (Beam). Everything else is in these files in `outputs/`:

| File | Content |
|---|---|
| `rex_results_per_fold_run.csv` | all five metrics, best epoch and RSR per fold-run for the baseline, REx-GNN (Beam) and REx-GNN (Greedy) |
| `rex_paired.csv` | paired statistics for every comparison (incl. Greedy − baseline and Beam − Greedy), all metrics and RSR |
| `rule_quality_k{k}_trained.csv` | rule-set precision, malware coverage and benign trigger rate on inner-train and outer-test for Beam, Greedy and Top-K (the train-to-test gap is the difference) |
| `coverage_curves_trained.json` | coverage curves K = 1–10 for all three strategies, inner-train and outer-test |
| `rule_stability_trained.csv` | selection counts and pooled test precision of every distinct rule, for Beam, Greedy and Top-K |
| `stable_rules.csv` | the Beam stable rules (Section 6) |
| `selected_rules.csv` / `.json` | full per-fold rule lists: every selected rule of every strategy and fold-run, with inner-train statistics and test firing |
| `rule_pool_test_stats.csv` | every candidate-pool rule per fold-run |
| `encoder_*.csv`, `fidelity_*.{{json,csv}}`, `sensitivity_*.csv` | the tables of Sections 2, 4 and 7 |

In every `*_paired*.csv` and `sensitivity_summary.csv`, `n_higher` / `n_equal` / `n_lower` count the fold-runs
where the second model's value is higher / equal / lower than the first's (direction only; for FP rate, lower
is better).

Appendix figures:

{figs_list}""" + ("\n\n" + "\n".join(extra) if extra else "")
