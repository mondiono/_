"""Maeco-Lite detection metrics on the test samples without a twin in the training or validation part of their fold.

    python scripts/maeco_no_twin_metrics.py

Reads:
    outputs/runs/pipeline/D1_s{seed}_f{fold}.json   stored test predictions of the baseline, REx-GNN (Greedy) and
                                                    REx-GNN (Beam)
    outputs_pe/twins.json                           twins of both datasets (scripts/pe_twins.py), type level
Writes:
    outputs/no_twin_metrics.json

Two test sets per fold-run: all test samples of the fold, and the test samples without a sample with identical facts
in the training or validation part of the fold. Every metric is recomputed from the stored per-sample predictions;
the script stops if a value on all test samples differs from the value stored in the run file. Nothing is fitted.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rexgnn.config import load_config  # noqa: E402
from rexgnn.stats import mean_std  # noqa: E402
from rexgnn.train import classification_metrics  # noqa: E402

OUT = ROOT / "outputs"
METRICS = ["accuracy", "precision", "recall", "fp_rate", "f1"]
VARIANTS = ["baseline", "greedy_trained", "beam_trained"]
SETS = ("all", "no_twin")


def read_json(path: Path):
    with open(path) as f:
        return json.load(f)


def main() -> None:
    cfg = load_config(str(ROOT / "config" / "default.yaml"), mode="full")
    folds = {r["fold"]: r for r in read_json(ROOT / "outputs_pe" / "twins.json")["D1"]["levels"]["type"]["folds"]}
    per_run, values = [], {v: {s: {m: [] for m in METRICS} for s in SETS} for v in VARIANTS}
    for seed in cfg["seeds"]:
        for fold in sorted(folds):
            run = read_json(OUT / "runs" / "pipeline" / f"D1_s{seed}_f{fold}.json")
            test, y = run["test_idx"], np.asarray(run["test_labels"])
            no_twin = set(folds[fold]["test_without_twin"])
            assert no_twin | set(folds[fold]["test_with_twin"]) == set(test)
            masks = {"all": np.ones(len(test), bool), "no_twin": np.array([t in no_twin for t in test])}
            row = {"seed": seed, "fold": fold, "n": {s: int(masks[s].sum()) for s in SETS}}
            for v in VARIANTS:
                preds = np.asarray(run["baseline_test_preds"] if v == "baseline" else run["rex"][v]["test_preds"])
                stored = run["baseline"] if v == "baseline" else run["rex"][v]
                row[v] = {}
                for s in SETS:
                    m = classification_metrics(y[masks[s]], preds[masks[s]])
                    if s == "all":   # the stored metrics must come out of the stored predictions
                        for k in METRICS:
                            assert abs(m[k] - stored[k]) < 1e-12, (v, seed, fold, k, m[k], stored[k])
                    row[v][s] = m
                    for k in METRICS:
                        values[v][s][k].append(m[k])
            per_run.append(row)
    result = {
        "dataset": "D1",
        "twin_level": "type",
        "test_samples": {"all": sum(f["test"] for f in folds.values()),
                         "no_twin": sum(len(f["test_without_twin"]) for f in folds.values()),
                         "with_twin": sum(f["with_twin"] for f in folds.values())},
        "summary": {v: {s: {k: list(mean_std(values[v][s][k])) for k in METRICS} for s in SETS} for v in VARIANTS},
        "per_fold_run": per_run,
    }
    with open(OUT / "no_twin_metrics.json", "w") as f:
        json.dump(result, f, indent=1)
    print(f"written {OUT / 'no_twin_metrics.json'}")


if __name__ == "__main__":
    main()
