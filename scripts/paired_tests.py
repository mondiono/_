"""Every paired comparison with two p-values.

p15 : rexgnn.stats.paired_stats over the 15 fold-runs (J = 15, df = 14, ratio 1/4), as in the paper.
p5  : the same test on seed-averaged fold values (J = 5, df = 4, ratio 1/4), because the three
      seeds share the same five outer test folds.
p15_r: J = 15 with ratio n_te / n_tr = |S_te| / |S_tr| (the model is fitted on S_tr only), for reference.

Usage: python scripts/paired_tests.py  ->  outputs/paired_tests.csv
The table scripts of the baselines import ``compare``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rexgnn.stats import paired_stats  # noqa: E402

RUNS = [(s, f) for s in range(3) for f in range(1, 6)]


def split_ratio() -> float:
    sp = json.load(open(ROOT / "outputs" / "splits.json"))["D1"]
    return float(np.mean([len(s["test"]) / len(s["train"]) for s in sp]))


RATIO_TR = split_ratio()


def compare(a: dict, b: dict, label: str, metric: str) -> dict:
    """a, b: {(seed, fold): value}; reports b - a."""
    runs = [r for r in RUNS if r in a and r in b and a[r] is not None and b[r] is not None]
    va, vb = [a[r] for r in runs], [b[r] for r in runs]
    full = paired_stats(va, vb)
    alt = paired_stats(va, vb, test_train_ratio=RATIO_TR)
    folds = sorted({f for _, f in runs})
    fa = [np.mean([a[(s, f)] for s in range(3) if (s, f) in runs]) for f in folds]
    fb = [np.mean([b[(s, f)] for s in range(3) if (s, f) in runs]) for f in folds]
    cons = paired_stats(fa, fb)
    return {"comparison": label, "metric": metric, "n": full["n"], "mean_a": float(np.mean(va)),
            "mean_b": float(np.mean(vb)), "diff": full["mean_diff"], "se15": full["se"],
            "higher/equal/lower (15)": f"{full['n_higher']}/{full['n_equal']}/{full['n_lower']}",
            "p15": full["p_corrected"], "p15_ratio_te_tr": alt["p_corrected"],
            "folds_higher/5": f"{cons['n_higher']}/{cons['n_equal']}/{cons['n_lower']}", "p5": cons["p_corrected"]}


def col(df: pd.DataFrame, m: str) -> dict:
    return {(int(r.seed), int(r.fold)): (None if pd.isna(r[m]) else float(r[m])) for _, r in df.iterrows()}


def main() -> None:
    O = ROOT / "outputs"
    rows = []
    rex = pd.read_csv(O / "rex_results_per_fold_run.csv")
    base = rex[rex.variant == "baseline"]
    for v in ("beam_trained", "greedy_trained"):
        d = rex[rex.variant == v]
        for m in ("accuracy", "precision", "recall", "fp_rate", "f1"):
            rows.append(compare(col(base, m), col(d, m), f"{v} - baseline", m))
        for m in ("rsr_global", "rsr_weighted"):
            rows.append(compare(col(d, "baseline_" + m), col(d, m), f"{v} - baseline", m))
    enc = pd.read_csv(O / "encoder_results_per_fold_run.csv")
    for ds in ("D1",):
        r = enc[(enc.dataset == ds) & (enc.encoder == "rgcn")]
        for e in ("rgat", "gcn", "sage"):
            o = enc[(enc.dataset == ds) & (enc.encoder == e)]
            for m in ("accuracy", "f1", "fp_rate"):
                rows.append(compare(col(o, m), col(r, m), f"{ds} rgcn - {e}", m))
    fid = {}
    for s, f in RUNS:
        fid[(s, f)] = json.load(open(O / "runs" / "pipeline" / f"D1_s{s}_f{f}.json"))["fidelity"]
    for k in ("1", "3", "5"):
        rows.append(compare({r: fid[r][k]["random"] for r in fid}, {r: fid[r][k]["trained"] for r in fid},
                            "fidelity trained - random", f"k={k}"))
    sen = pd.read_csv(O / "sensitivity_lambda.csv")
    sen = sen[sen.dataset == "D1"]
    b0 = sen[sen["lambda"] == 0.0]
    for lam in sorted(sen["lambda"].unique()):
        if lam == 0.0:
            continue
        L = sen[sen["lambda"] == lam]
        for m in ("accuracy", "f1", "fp_rate", "rsr_global"):
            rows.append(compare(col(b0, m), col(L, m), f"lambda {lam:g} - 0", m))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "outputs" / "paired_tests.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.max_columns", 20):
        print(f"ratio |S_te|/|S_tr| = {RATIO_TR:.4f}")
        print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
