"""Tables and paired statistics for PGExplainer ranked by its MLP logits.

Inputs : outputs/baselines/pgexplainer_logits/res_s*_f*.json   (scripts/pgexplainer_logits.py)
         outputs/baselines/pgexplainer/res_s*_f*.json           (float32 / float64-sigmoid scores, for comparison)
         outputs/baselines/gnnexplainer_rules/rules_s*_f*.json, outputs/runs/pipeline/D1_s*_f*.json
Output : outputs/baselines/pgexplainer_logits/summary.md and summary.json
Statistics as in scripts/pgexplainer_summary.py (population std; scripts/paired_tests.py::compare).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pgexplainer_summary import BASE, QUALITY, RUNS, fmt_stats, ms, patterns, stat_row  # noqa: E402

OUT = BASE / "pgexplainer_logits"


def main() -> None:
    res = {r: json.load(open(OUT / f"res_s{r[0]}_f{r[1]}.json")) for r in RUNS}
    old = {r: json.load(open(BASE / "pgexplainer" / f"res_s{r[0]}_f{r[1]}.json")) for r in RUNS}
    gx = {r: json.load(open(BASE / "gnnexplainer_rules" / f"rules_s{r[0]}_f{r[1]}.json"))["gnnexplainer"] for r in RUNS}
    stored = {r: json.load(open(ROOT / "outputs" / "runs" / "pipeline" / f"D1_s{r[0]}_f{r[1]}.json")) for r in RUNS}
    md, js = [], {}

    keys = list(res[RUNS[0]]["checks"])
    md += ["## Checks (15 fold-runs)", "", "| Check | Result |", "|---|---|"]
    js["checks"] = {}
    for k in keys:
        vals = [res[r]["checks"][k] for r in RUNS]
        js["checks"][k] = (all(vals) if isinstance(vals[0], bool) else max(vals))
        md.append(f"| {k} | " + (f"{sum(vals)} / 15" if isinstance(vals[0], bool) else f"max {max(vals):.3g}") + " |")
    same_loss = sum(res[r]["loss_equals_main_run"] for r in RUNS)
    js["checks"]["loss_equals_main_run"] = same_loss
    md.append(f"| first- and last-epoch training loss identical to the main run | {same_loss} / 15 |")

    md += ["", "## Ties among the allowed sample edges (sums over 15 fold-runs)", "",
           "| Scores | Samples | With 2+ allowed edges | Samples with any equal scores | Equal neighbouring score pairs | Top-1 boundary tied | Top-3 boundary tied | Top-5 boundary tied |",
           "|---|---|---|---|---|---|---|---|"]
    js["ties"] = {}
    for key, name in (("ties_test", "log scores, test samples"), ("ties_all", "log scores, all samples")):
        tot = {f: sum(res[r][key][f] for r in RUNS) for f in res[RUNS[0]][key]}
        js["ties"][key] = tot
        md.append(f"| {name} | " + " | ".join(str(v) for v in tot.values()) + " |")
    for key, name in (("float64_test", "float64 sigmoid, test samples (main run)"), ("float32_test", "float32, test samples (main run)")):
        t = {f: sum(old[r]["ties"][key][f] for r in RUNS) for f in old[RUNS[0]]["ties"][key]}
        md.append(f"| {name} | {t['samples']} | {t['samples_with_2+_edges']} | n/a | n/a | {t['top1_boundary_tied']} | "
                  f"{t['top3_boundary_tied']} | {t['top5_boundary_tied']} |")
    nf = sum(res[r]["allowed_sample_edge_scores"]["not_finite"] for r in RUNS)
    js["not_finite_scores"] = nf
    js["score_range"] = [min(res[r]["allowed_sample_edge_scores"]["min"] for r in RUNS),
                         max(res[r]["allowed_sample_edge_scores"]["max"] for r in RUNS)]
    js["logit_range"] = [min(res[r]["logit_stats"]["min"] for r in RUNS), max(res[r]["logit_stats"]["max"] for r in RUNS)]
    md += ["", f"Allowed sample-edge scores that are not finite: {nf}. Log-score range: {js['score_range'][0]:.1f} to "
               f"{js['score_range'][1]:.3g}. MLP logit range over all subgraph edges: {js['logit_range'][0]:.1f} to {js['logit_range'][1]:.1f}."]

    # ---------------------------------------------------------------- fidelity
    cols = (("trained", "Trained"), ("untrained", "Untrained"), ("random", "Random"), ("gnnexplainer", "GNNExplainer"),
            ("pgexplainer_logits", "PGExplainer (logits)"), ("pgexplainer_float64", "PGExplainer (float64 sigmoid)"),
            ("pgexplainer", "PGExplainer (float32 masks)"))
    fid = {c: {k: {r: res[r]["fidelity"][k][c] for r in RUNS} for k in ("1", "3", "5")} for c, _ in cols}
    md += ["", "## Table 3: fidelity@k on S_te (mean ± population std over 15 fold-runs)", "",
           "| k | " + " | ".join(n for _, n in cols) + " |", "|---|" + "---|" * len(cols)]
    js["table3"] = {}
    for k in ("1", "3", "5"):
        md.append(f"| {k} | " + " | ".join(ms(fid[c][k].values()) for c, _ in cols) + " |")
        js["table3"][k] = {c: {"mean": float(np.mean(list(fid[c][k].values()))), "std": float(np.std(list(fid[c][k].values())))}
                           for c, _ in cols}
    rows = []
    for pgc in ("pgexplainer_logits", "pgexplainer_float64"):
        for other in ("trained", "gnnexplainer", "random", "untrained"):
            for k in ("1", "3", "5"):
                rows.append(stat_row(fid[other][k], fid[pgc][k], f"{pgc} − {other}", f"fidelity@{k}"))
    for k in ("1", "3", "5"):
        rows.append(stat_row(fid["pgexplainer_float64"][k], fid["pgexplainer_logits"][k],
                             "pgexplainer_logits − pgexplainer_float64", f"fidelity@{k}"))
    js["table3_stats"] = rows
    md += ["", "### Paired comparisons, fidelity@k", "", fmt_stats(rows)]

    # ---------------------------------------------------------------- rules
    def heads_q(r, s):
        return stored[r]["rules"]["trained"]["quality_k"][s]["test"]

    def heads_sel(r, s):
        t = stored[r]["rules"]["trained"]
        return [t["pool"][i]["pattern"] for i in t["selected"][s]]

    src = {"Trained heads": (heads_q, heads_sel),
           "GNNExplainer": (lambda r, s: gx[r]["quality_k"][s]["test"], lambda r, s: gx[r]["selected"][s]),
           "PGExplainer (logits)": (lambda r, s: res[r]["pgexplainer_logits"]["quality_k"][s]["test"],
                                    lambda r, s: res[r]["pgexplainer_logits"]["selected"][s]),
           "PGExplainer (float64 sigmoid)": (lambda r, s: old[r]["pgexplainer_float64"]["quality_k"][s]["test"],
                                             lambda r, s: old[r]["pgexplainer_float64"]["selected"][s]),
           "PGExplainer (float32 masks)": (lambda r, s: old[r]["pgexplainer"]["quality_k"][s]["test"],
                                           lambda r, s: old[r]["pgexplainer"]["selected"][s])}
    md += ["", "## Table 4: rule sets with K = 6 on S_te (mean ± population std over 15 fold-runs)", "",
           "| Rules from | Strategy | Precision | Malware coverage | Benign trigger rate | Mean number of rules | Fold-runs with < 6 rules |",
           "|---|---|---|---|---|---|---|"]
    js["table4"] = {}
    for strat in ("beam", "greedy", "topk"):
        for name, (q, _) in src.items():
            n = [q(r, strat)["n_rules"] for r in RUNS]
            vals = {m: [q(r, strat)[m] for r in RUNS] for m, _ in QUALITY}
            md.append(f"| {name} | {strat} | " + " | ".join(ms(vals[m]) for m, _ in QUALITY)
                      + f" | {np.mean(n):.2f} | {sum(x < 6 for x in n)} |")
            js["table4"][f"{name} / {strat}"] = {**{m: {"mean": float(np.mean(vals[m])), "std": float(np.std(vals[m]))}
                                                    for m, _ in QUALITY}, "mean_n_rules": float(np.mean(n)),
                                                 "runs_lt6": sum(x < 6 for x in n)}
    srows = []
    for pgc in ("PGExplainer (logits)", "PGExplainer (float64 sigmoid)"):
        for strat in ("beam", "greedy"):
            for other in ("Trained heads", "GNNExplainer"):
                for m, short in QUALITY:
                    srows.append(stat_row({r: src[other][0](r, strat)[m] for r in RUNS},
                                          {r: src[pgc][0](r, strat)[m] for r in RUNS}, f"{pgc} − {other} ({strat})", short))
    js["table4_stats"] = srows
    md += ["", "### Paired comparisons, rule quality on S_te", "", fmt_stats(srows)]

    md += ["", "### Beam rules shared per fold-run (rules compared as sets of conditions)", "",
           "| Pair | Mean shared rules | Min | Max | Fold-runs with 0 shared |", "|---|---|---|---|---|"]
    js["shared_beam_rules"] = {}
    for x, y in (("PGExplainer (logits)", "Trained heads"), ("PGExplainer (logits)", "GNNExplainer"),
                 ("PGExplainer (logits)", "PGExplainer (float64 sigmoid)"),
                 ("PGExplainer (float64 sigmoid)", "Trained heads"), ("PGExplainer (float64 sigmoid)", "GNNExplainer"),
                 ("GNNExplainer", "Trained heads")):
        sh = [len(patterns(src[x][1](r, "beam")) & patterns(src[y][1](r, "beam"))) for r in RUNS]
        js["shared_beam_rules"][f"{x} / {y}"] = sh
        md.append(f"| {x} and {y} | {np.mean(sh):.2f} | {min(sh)} | {max(sh)} | {sum(v == 0 for v in sh)} |")
    same = sum(patterns(src["PGExplainer (logits)"][1](r, "beam")) == patterns(src["PGExplainer (float64 sigmoid)"][1](r, "beam"))
               for r in RUNS)
    js["beam_set_same_as_float64"] = same
    pools = [res[r]["pgexplainer_logits"]["pool_size"] for r in RUNS]
    md += ["", f"Fold-runs in which the logit Beam set equals the float64-sigmoid Beam set: {same} of 15. "
               f"Candidate pool size (logits): mean {np.mean(pools):.1f}, min {min(pools)}."]

    md += ["", "## Per fold-run (logit scores)", "",
           "| Fold-run | fid@1 | fid@3 | fid@5 | Beam rules | Beam precision | Beam coverage | Beam BTR | Seconds |", "|---|---|---|---|---|---|---|---|---|"]
    for r in RUNS:
        q = res[r]["pgexplainer_logits"]["quality_k"]["beam"]["test"]
        md.append(f"| s{r[0]} f{r[1]} | " + " | ".join(f"{res[r]['fidelity'][k]['pgexplainer_logits']:.3f}" for k in ("1", "3", "5"))
                  + f" | {q['n_rules']} | {q['precision']:.3f} | {q['malware_coverage']:.3f} | {q['benign_trigger_rate']:.3f} | "
                    f"{res[r]['seconds']['total']} |")
    js["mean_seconds"] = {f: float(np.mean([res[r]["seconds"][f] for r in RUNS])) for f in res[RUNS[0]]["seconds"]}
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    json.dump(js, open(OUT / "summary.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
