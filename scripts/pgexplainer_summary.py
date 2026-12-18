"""Tables and paired statistics for the PGExplainer baseline (reads the per-fold-run result files only).

Inputs : outputs/baselines/pgexplainer/res_s*_f*.json                 (scripts/pgexplainer_fidelity.py)
         outputs/baselines/gnnexplainer_rules/rules_s*_f*.json      (GNNExplainer rules)
         outputs/runs/pipeline/D1_s*_f*.json                      (trained heads, stored)
Output : outputs/baselines/pgexplainer/summary[_<dir>].md and .json
Statistics: scripts/paired_tests.py::compare (corrected paired t-test, p15 over 15 fold-runs and p5 over
seed-averaged folds). Standard deviations are population standard deviations (ddof = 0), as in the paper.

Usage: python scripts/pgexplainer_summary.py [--dir full_embeddings]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from paired_tests import RUNS, compare  # noqa: E402

BASE = ROOT / "outputs" / "baselines"
QUALITY = (("precision", "precision"), ("malware_coverage", "coverage"), ("benign_trigger_rate", "BTR"))


def ms(values) -> str:
    v = np.array([x for x in values if x is not None], dtype=float)
    return f"{v.mean():.3f} ± {v.std():.3f}"


def stat_row(a: dict, b: dict, label: str, metric: str) -> dict:
    c = compare(a, b, label, metric)
    return {"comparison": label, "metric": metric, "mean_a": c["mean_a"], "mean_b": c["mean_b"], "diff": c["diff"],
            "counts15": c["higher/equal/lower (15)"], "p15": c["p15"], "counts5": c["folds_higher/5"], "p5": c["p5"]}


def fmt_stats(rows: list[dict]) -> str:
    out = ["| Comparison (b − a) | Metric | a | b | Difference | Higher / equal / lower (15) | p15 | Folds higher / equal / lower (5) | p5 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['comparison']} | {r['metric']} | {r['mean_a']:.3f} | {r['mean_b']:.3f} | {r['diff']:+.3f} | "
                   f"{r['counts15']} | {r['p15']:.3f} | {r['counts5']} | {r['p5']:.3f} |")
    return "\n".join(out)


def patterns(selected) -> set:
    return {frozenset(p) for p in selected}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="", help="sub-directory of outputs/baselines/pgexplainer with the result files")
    a = ap.parse_args()
    src = BASE / "pgexplainer" / a.dir
    res = {r: json.load(open(src / f"res_s{r[0]}_f{r[1]}.json")) for r in RUNS}
    gx = {r: json.load(open(BASE / "gnnexplainer_rules" / f"rules_s{r[0]}_f{r[1]}.json"))["gnnexplainer"] for r in RUNS}
    stored = {r: json.load(open(ROOT / "outputs" / "runs" / "pipeline" / f"D1_s{r[0]}_f{r[1]}.json")) for r in RUNS}
    md, js = [], {"n_fold_runs": len(res), "source": str(src.relative_to(ROOT))}

    checks = {k: all(res[r]["checks"][k] for r in RUNS) for k in res[RUNS[0]]["checks"]}
    js["checks_all_15"] = checks
    md += ["## Reproduction checks (all 15 fold-runs)", "", "| Check | Holds in 15 / 15 |", "|---|---|"]
    md += [f"| {k} | {'yes' if v else 'NO'} |" for k, v in checks.items()]

    # ---------------------------------------------------------------- Table 3
    cols = (("trained", "Trained"), ("untrained", "Untrained"), ("random", "Random"), ("gnnexplainer", "GNNExplainer"),
            ("pgexplainer", "PGExplainer"), ("pgexplainer_float64", "PGExplainer (float64 sigmoid)"))
    fid = {c: {k: {r: res[r]["fidelity"][k][c] for r in RUNS} for k in ("1", "3", "5")} for c, _ in cols}
    md += ["", "## Table 3: fidelity@k on S_te (mean ± population std over 15 fold-runs)", "",
           "| k | " + " | ".join(n for _, n in cols) + " |", "|---|" + "---|" * len(cols)]
    js["table3"] = {}
    for k in ("1", "3", "5"):
        md.append(f"| {k} | " + " | ".join(ms(fid[c][k].values()) for c, _ in cols) + " |")
        js["table3"][k] = {c: {"mean": float(np.mean(list(fid[c][k].values()))),
                               "std": float(np.std(list(fid[c][k].values())))} for c, _ in cols}
    rows = []
    for pg in ("pgexplainer", "pgexplainer_float64"):
        for other in ("trained", "gnnexplainer", "random", "untrained"):
            for k in ("1", "3", "5"):
                rows.append(stat_row(fid[other][k], fid[pg][k], f"{pg} − {other}", f"fidelity@{k}"))
    js["table3_stats"] = rows
    md += ["", "### Paired comparisons, fidelity@k", "", fmt_stats(rows)]

    # ---------------------------------------------------------------- ties
    md += ["", "## Ties in the PGExplainer scores of the allowed sample edges", "",
           "| Scores | Samples | With 2+ allowed edges | All scores exactly 0 | Top-1 boundary tied | Top-3 boundary tied | Top-5 boundary tied |",
           "|---|---|---|---|---|---|---|"]
    js["ties"] = {}
    for key in ("float32_all", "float32_test", "float64_all", "float64_test"):
        tot = {f: sum(res[r]["ties"][key][f] for r in RUNS) for f in res[RUNS[0]]["ties"][key]}
        js["ties"][key] = tot
        md.append(f"| {key} (sum over 15 fold-runs) | " + " | ".join(str(v) for v in tot.values()) + " |")
    zeros = {f: sum(res[r]["allowed_sample_edge_scores"][f] for r in RUNS) for f in ("n", "exactly_0_float32", "exactly_0_float64")}
    js["allowed_sample_edge_scores"] = zeros
    js["mlp_logit_stats"] = {f"{s}_{f}": res[(s, f)]["mlp_logit_stats"] for s, f in RUNS}
    js["mask_stats"] = {f"{s}_{f}": res[(s, f)]["mask_stats"] for s, f in RUNS}
    md += ["", f"Allowed sample-edge scores over 15 fold-runs: {zeros['n']}; exactly 0 in float32: {zeros['exactly_0_float32']} "
               f"({zeros['exactly_0_float32'] / zeros['n']:.1%}); exactly 0 with the float64 sigmoid: {zeros['exactly_0_float64']} "
               f"({zeros['exactly_0_float64'] / zeros['n']:.1%}).",
           f"Share of MLP logits below -103 (float32 sigmoid = 0), per fold-run: min "
           f"{min(res[r]['mlp_logit_stats']['share_below_-103'] for r in RUNS):.3f}, max "
           f"{max(res[r]['mlp_logit_stats']['share_below_-103'] for r in RUNS):.3f}; mean mask per fold-run: min "
           f"{min(res[r]['mask_stats']['mean'] for r in RUNS):.2e}, max {max(res[r]['mask_stats']['mean'] for r in RUNS):.2e}."]

    # ---------------------------------------------------------------- Table 4
    def heads_q(r, strat):
        return stored[r]["rules"]["trained"]["quality_k"][strat]["test"]

    def heads_sel(r, strat):
        t = stored[r]["rules"]["trained"]
        return [t["pool"][i]["pattern"] for i in t["selected"][strat]]

    sources = {"Trained heads": (heads_q, heads_sel),
               "GNNExplainer": (lambda r, s: gx[r]["quality_k"][s]["test"], lambda r, s: gx[r]["selected"][s]),
               "PGExplainer": (lambda r, s: res[r]["pgexplainer"]["quality_k"][s]["test"],
                               lambda r, s: res[r]["pgexplainer"]["selected"][s]),
               "PGExplainer (float64 sigmoid)": (lambda r, s: res[r]["pgexplainer_float64"]["quality_k"][s]["test"],
                                                 lambda r, s: res[r]["pgexplainer_float64"]["selected"][s])}
    md += ["", "## Table 4: rule sets with K = 6 on S_te (mean ± population std over 15 fold-runs)", "",
           "| Rules from | Strategy | Precision | Malware coverage | Benign trigger rate | Mean number of rules | Fold-runs with < 6 rules | Fold-runs with 0 rules |",
           "|---|---|---|---|---|---|---|---|"]
    js["table4"], srows = {}, []
    for strat in ("beam", "greedy", "topk"):
        for name, (q, _) in sources.items():
            n = [q(r, strat)["n_rules"] for r in RUNS]
            vals = {m: [q(r, strat)[m] for r in RUNS] for m, _ in QUALITY}
            md.append(f"| {name} | {strat} | " + " | ".join(ms(vals[m]) for m, _ in QUALITY)
                      + f" | {np.mean(n):.2f} | {sum(x < 6 for x in n)} | {sum(x == 0 for x in n)} |")
            js["table4"][f"{name} / {strat}"] = {**{m: {"mean": float(np.mean([v for v in vals[m] if v is not None])),
                                                        "std": float(np.std([v for v in vals[m] if v is not None])),
                                                        "n": sum(v is not None for v in vals[m])} for m, _ in QUALITY},
                                                 "mean_n_rules": float(np.mean(n)), "runs_lt6": sum(x < 6 for x in n)}
    for strat in ("beam", "greedy"):
        for pg in ("PGExplainer", "PGExplainer (float64 sigmoid)"):
            for other in ("Trained heads", "GNNExplainer"):
                for m, short in QUALITY:
                    srows.append(stat_row({r: sources[other][0](r, strat)[m] for r in RUNS},
                                          {r: sources[pg][0](r, strat)[m] for r in RUNS},
                                          f"{pg} − {other} ({strat})", short))
    js["table4_stats"] = srows
    md += ["", "### Paired comparisons, rule quality on S_te", "", fmt_stats(srows)]

    md += ["", "### Beam rules shared per fold-run (rules compared as sets of conditions)", "",
           "| Pair | Mean shared rules | Min | Max | Fold-runs with 0 shared |", "|---|---|---|---|---|"]
    js["shared_beam_rules"] = {}
    for x, y in (("PGExplainer", "Trained heads"), ("PGExplainer", "GNNExplainer"),
                 ("PGExplainer (float64 sigmoid)", "Trained heads"), ("PGExplainer (float64 sigmoid)", "GNNExplainer"),
                 ("GNNExplainer", "Trained heads")):
        sh = [len(patterns(sources[x][1](r, "beam")) & patterns(sources[y][1](r, "beam"))) for r in RUNS]
        js["shared_beam_rules"][f"{x} / {y}"] = sh
        md.append(f"| {x} and {y} | {np.mean(sh):.2f} | {min(sh)} | {max(sh)} | {sum(v == 0 for v in sh)} |")
    pool = {n: [v for v in vals] for n, vals in (("PGExplainer", [res[r]["pgexplainer"]["pool_size"] for r in RUNS]),
                                                  ("PGExplainer (float64 sigmoid)", [res[r]["pgexplainer_float64"]["pool_size"] for r in RUNS]),
                                                  ("GNNExplainer", [gx[r]["pool_size"] for r in RUNS]),
                                                  ("Trained heads", [stored[r]["rules"]["trained"]["pool_size"] for r in RUNS]))}
    js["pool_size"] = pool
    md += ["", "Candidate pool size per fold-run (mean, min): " + "; ".join(f"{n} {np.mean(v):.1f}, {min(v)}" for n, v in pool.items()) + "."]

    # ---------------------------------------------------------------- per fold-run and time
    md += ["", "## Per fold-run", "",
           "| Fold-run | fid@1 | fid@3 | fid@5 | Beam rules | Beam precision | Beam coverage | Beam BTR | MLP training (s) | Explaining 960 (s) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in RUNS:
        q, sec = res[r]["pgexplainer"]["quality_k"]["beam"]["test"], res[r]["seconds"]
        prec = "n/a" if q["precision"] is None else f"{q['precision']:.3f}"
        md.append(f"| s{r[0]} f{r[1]} | " + " | ".join(f"{res[r]['fidelity'][k]['pgexplainer']:.3f}" for k in ("1", "3", "5"))
                  + f" | {q['n_rules']} | {prec} | {q['malware_coverage']:.3f} | {q['benign_trigger_rate']:.3f} | "
                    f"{sec['pg_train']} | {sec['pg_explain']} |")
    js["seconds_parallel_runs"] = {f: float(np.mean([res[r]["seconds"][f] for r in RUNS])) for f in res[RUNS[0]]["seconds"]}
    name = "summary" + ("_" + a.dir if a.dir else "")
    (BASE / "pgexplainer" / f"{name}.md").write_text("\n".join(md) + "\n")
    json.dump(js, open(BASE / "pgexplainer" / f"{name}.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
