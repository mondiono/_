"""GNNExplainer against the trained explainer heads on Maeco-Lite: fidelity@k and rule quality at K = 6.

    python scripts/gnnexplainer_tables.py

Reads:
    outputs/baselines/gnnexplainer/res_s{seed}_f{fold}.json          fidelity@k of the three rankings (gnnexplainer_fidelity.py)
    outputs/baselines/gnnexplainer_rules/rules_s{seed}_f{fold}.json  rules selected from the GNNExplainer ranking (gnnexplainer_rules.py)
    outputs/runs/pipeline/D1_s{seed}_f{fold}.json                    rules selected from the trained heads
Writes, under outputs/baselines/:
    gnnexplainer_fidelity.csv       fidelity@k, mean and population std over the 15 fold-runs
    gnnexplainer_rule_quality.csv   rule-set quality on the test folds per strategy and explainer
    gnnexplainer_paired.csv         paired differences with both p-values (paired_tests.compare)
    gnnexplainer_per_fold_run.csv   per fold-run: checks, shared Beam rules, rule counts, seconds
"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from paired_tests import compare
load = lambda p: json.load(open(p))
R = {(r["seed"], r["fold"]): r for r in (load(p) for p in sorted(glob.glob(str(ROOT / "outputs/baselines/gnnexplainer/res_*.json"))))}
G = {x: load(ROOT / f"outputs/baselines/gnnexplainer_rules/rules_s{x[0]}_f{x[1]}.json")["gnnexplainer"] for x in R}
H = {x: load(ROOT / f"outputs/runs/pipeline/D1_s{x[0]}_f{x[1]}.json")["rules"]["trained"] for x in R}
SRC = {"heads": H, "gnnexplainer": G}
ms = lambda v: (float(np.mean(v)), float(np.std(v)))          # population std, as in the paper
per_run, fid_rows, rule_rows, paired = [], [], [], []
for (s, f), r in R.items():
    heads_beam = {tuple(H[(s, f)]["pool"][i]["pattern"]) for i in H[(s, f)]["selected"]["beam"]}
    gnnx_beam = {tuple(p) for p in G[(s, f)]["selected"]["beam"]}
    per_run.append({"seed": s, "fold": f, "reproduces_stored_test_preds": r["reproduces_stored_run"],
                    "trained_fidelity_equals_stored": all(r["fidelity"][k]["trained"] == r["stored_fidelity"][k]["trained"] and r["fidelity"][k]["random"] == r["stored_fidelity"][k]["random"] for k in "135"),
                    "shared_beam_rules": len(heads_beam & gnnx_beam), "n_beam_heads": len(heads_beam), "n_beam_gnnx": len(gnnx_beam),
                    "pool_gnnx": G[(s, f)]["pool_size"], "sec_stage2_heads": r["seconds"]["stage2_heads"], "sec_gnnexplainer": r["seconds"]["gnnexplainer"]})
for k in "135":
    row = {"k": k}
    for src in ("trained", "gnnexplainer", "random"):
        row[src], row[src + "_std"] = ms([r["fidelity"][k][src] for r in R.values()])
    fid_rows.append(row)
    for a, b in (("random", "trained"), ("gnnexplainer", "trained"), ("random", "gnnexplainer")):
        paired.append(compare({x: r["fidelity"][k][a] for x, r in R.items()}, {x: r["fidelity"][k][b] for x, r in R.items()}, f"fidelity {b} - {a}", f"k={k}"))
Q = ("precision", "malware_coverage", "benign_trigger_rate")
for strat in ("beam", "greedy", "topk"):
    for src in ("heads", "gnnexplainer"):
        row = {"strategy": strat, "explainer": src, "n": len(R)}
        for q in Q:
            v = [SRC[src][x]["quality_k"][strat]["test"][q] for x in R]
            row["n_undefined_" + q] = sum(x is None for x in v)
            row[q], row[q + "_std"] = ms([x for x in v if x is not None])
        row["mean_n_rules"] = float(np.mean([SRC[src][x]["quality_k"][strat]["test"]["n_rules"] for x in R]))
        rule_rows.append(row)
    for q in Q:
        paired.append(compare({x: H[x]["quality_k"][strat]["test"][q] for x in R},
                              {x: G[x]["quality_k"][strat]["test"][q] for x in R}, f"rules {strat}: gnnexplainer - heads", q))
out = ROOT / "outputs/baselines"
pd.DataFrame(per_run).sort_values(["seed", "fold"]).to_csv(out / "gnnexplainer_per_fold_run.csv", index=False)
pd.DataFrame(fid_rows).to_csv(out / "gnnexplainer_fidelity.csv", index=False); pd.DataFrame(rule_rows).to_csv(out / "gnnexplainer_rule_quality.csv", index=False)
pd.DataFrame(paired).to_csv(out / "gnnexplainer_paired.csv", index=False)
with pd.option_context("display.width", 260, "display.max_columns", 30, "display.max_rows", 100):
    print(pd.DataFrame(per_run).sort_values(["seed", "fold"]).to_string(index=False)); print(pd.DataFrame(fid_rows).round(3).to_string(index=False))
    print(pd.DataFrame(rule_rows).round(3).to_string(index=False)); print(pd.DataFrame(paired).drop(columns=["p15_ratio_te_tr"]).round(4).to_string(index=False))
