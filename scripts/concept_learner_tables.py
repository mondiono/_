"""Concept learners: Table 2 learner rows and the paired comparison with REx-GNN (Beam), from a concept-learner
result directory (default: the stored results in outputs/concept_learners/).
OCEL / CELOE results that exist for seed 0 only are reused for seeds 1 and 2;
this is flagged in the output (column learner_seeds_available).

Usage: python scripts/concept_learner_tables.py [result_dir] [tag]
Output: outputs/baselines/concept_learners_summary.csv and concept_learners_paired.csv; with a tag, the tag is
added to the file names (concept_learners_<tag>_summary.csv), so that another result directory does not replace
the stored tables."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from paired_tests import compare, col
src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/concept_learners"
name = "concept_learners" + ("_" + sys.argv[2] if len(sys.argv) > 2 else "")
cl = pd.DataFrame([json.load(open(p)) for p in glob.glob(str(src / "res_*.json"))])
rex = pd.read_csv(ROOT / "outputs/rex_results_per_fold_run.csv")
beam = col(rex[rex.variant == "beam_trained"], "accuracy")
M = ["accuracy", "precision", "recall", "fp_rate", "f1"]
summ, rows = [], []
for alg in sorted(cl.alg.unique()):
    d = cl[cl.alg == alg]
    seeds = sorted(d.seed.unique())
    summ.append({"alg": alg, "n_runs": len(d), "seeds": seeds, **{m: d[m].mean() for m in M},
                 **{m + "_std": d[m].std(ddof=0) for m in M}, "mean_seconds": d.seconds.mean()})
    for m in M:
        a = {}
        for s in range(3):
            for f in range(1, 6):
                h = d[(d.seed == s) & (d.fold == f)]
                if h.empty: h = d[(d.seed == seeds[0]) & (d.fold == f)]
                a[(s, f)] = float(h.iloc[0][m])
        r = compare(a, col(rex[rex.variant == "beam_trained"], m), f"beam - {alg}", m)
        r["learner_seeds_available"] = len(seeds); rows.append(r)
pd.DataFrame(summ).to_csv(ROOT / f"outputs/baselines/{name}_summary.csv", index=False)
pd.DataFrame(rows).to_csv(ROOT / f"outputs/baselines/{name}_paired.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(pd.DataFrame(summ)[["alg", "n_runs", "seeds"] + M + ["mean_seconds"]].round(3).to_string(index=False))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
