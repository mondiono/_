"""Encoder comparison on the typed PE Malware graph: tables from the stored Stage 1 fold-runs.

    python scripts/pe_encoder_tables.py

Reads:
    outputs_pe/runs/stage1/PE_{encoder}_s{seed}_f{fold}.json   Stage 1 fold-runs of R-GCN, RGAT, GCN and GraphSAGE
    outputs_pe/splits.json, outputs_pe/twins.json              folds; test samples with / without an identical twin
Writes, all under outputs_pe/:
    encoder_test_predictions.csv      one row per encoder, fold-run and test sample
    encoders_typed_per_fold_run.csv   metrics per encoder, fold-run and test subset
    encoders_typed_paired.csv         paired comparisons of each encoder with R-GCN
    encoders_typed_tables.json        mean and std over the 15 fold-runs, paired statistics, best-encoder counts

Test subsets: all test samples, the test samples without an identical twin in the training or validation part of
their fold, and the test samples with such a twin. Every metric is recomputed from the stored per-sample test
predictions; the script stops if a recomputed value on all test samples differs from the value stored in the
run file. Nothing is fitted.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rexgnn.config import load_config  # noqa: E402
from rexgnn.data import load_graph  # noqa: E402
from rexgnn.stats import mean_std, paired_stats  # noqa: E402
from rexgnn.train import classification_metrics  # noqa: E402

OUT = ROOT / "outputs_pe"
ENCODERS = ["rgcn", "rgat", "gcn", "sage"]
METRICS = ["accuracy", "precision", "recall", "fp_rate", "f1"]
PAIRED_METRICS = ["accuracy", "f1", "fp_rate"]
SUBSETS = ("all", "no_twin", "with_twin")
GRAPH = "typed"


def read_json(path: Path):
    with open(path) as f:
        return json.load(f)


def load_everything() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cfg = load_config(str(ROOT / "config" / "pe_malware.yaml"), mode="full")
    labels = np.asarray(load_graph("PE", str(ROOT / cfg["datasets"]["PE"]["path"])).labels)
    splits = read_json(OUT / "splits.json")["PE"]
    twins = {r["fold"]: r for r in read_json(OUT / "twins.json")["PE"]["levels"]["type"]["folds"]}
    rows, preds, sizes = [], [], {}
    for enc in ENCODERS:
        for seed in cfg["seeds"]:
            for split in splits:
                fold = split["fold"]
                run = read_json(OUT / "runs" / "stage1" / f"PE_{enc}_s{seed}_f{fold}.json")
                test = np.asarray(split["test"])
                pred = np.asarray(run["test_preds"])
                assert len(pred) == len(test) and run["seed"] == seed and run["fold"] == fold
                no_twin = set(twins[fold]["test_without_twin"])
                assert no_twin | set(twins[fold]["test_with_twin"]) == set(test.tolist())
                has_twin = np.array([t not in no_twin for t in test])
                masks = {"all": np.ones(len(test), bool), "no_twin": ~has_twin, "with_twin": has_twin}
                for subset, mask in masks.items():
                    m = classification_metrics(labels[test][mask], pred[mask])
                    if subset == "all":   # the stored metrics must come out of the stored predictions
                        for k in METRICS:
                            assert abs(m[k] - run[k]) < 1e-12, (enc, seed, fold, k, m[k], run[k])
                    rows.append({"graph": GRAPH, "encoder": enc, "seed": seed, "fold": fold, "subset": subset,
                                 "n": int(mask.sum()), "n_malware": int(labels[test][mask].sum()), **m,
                                 "best_epoch": run["best_epoch"], "epochs_run": run["epochs_run"],
                                 "train_seconds": run["train_seconds"]})
                    sizes.setdefault(subset, {})[fold] = int(mask.sum())
                preds += [{"encoder": enc, "seed": seed, "fold": fold, "sample": int(t), "label": int(labels[t]),
                           "prediction": int(p), "twin_in_train_or_val": int(h)}
                          for t, p, h in zip(test, pred, has_twin)]
    return pd.DataFrame(rows), pd.DataFrame(preds), sizes


def tables(df: pd.DataFrame) -> dict:
    out = {"summary": {}, "paired_vs_rgcn": {}, "rank": {}}
    key = ["seed", "fold"]
    for subset in SUBSETS:
        d = df[df.subset == subset]
        get = lambda e: d[d.encoder == e].set_index(key).sort_index()  # noqa: E731
        out["summary"][subset] = {GRAPH: {e: {**{m: mean_std(get(e)[m]) for m in METRICS}, "n": len(get(e)),
                                              "best_epoch": mean_std(get(e)["best_epoch"])[0]} for e in ENCODERS}}
        out["paired_vs_rgcn"][subset] = {GRAPH: {e: {m: paired_stats(get("rgcn")[m], get(e)[m]) for m in METRICS}
                                                 for e in ENCODERS[1:]}}
        # in how many fold-runs is each encoder the best (ties counted for every tied encoder)
        out["rank"][subset] = {GRAPH: {}}
        for m in PAIRED_METRICS:
            wide = pd.DataFrame({e: get(e)[m] for e in ENCODERS})
            best = wide.min(axis=1) if m == "fp_rate" else wide.max(axis=1)
            out["rank"][subset][GRAPH][m] = {e: int((np.abs(wide[e] - best) < 1e-12).sum()) for e in ENCODERS}
    return out


def main() -> None:
    df, preds, sizes = load_everything()
    t = tables(df)
    df.to_csv(OUT / "encoders_typed_per_fold_run.csv", index=False)
    preds.to_csv(OUT / "encoder_test_predictions.csv", index=False)
    rows = []
    for subset in SUBSETS:
        for e, comp in t["paired_vs_rgcn"][subset][GRAPH].items():
            rows += [{"comparison": f"{e} - rgcn", "graph": GRAPH, "subset": subset, "metric": m, **comp[m]} for m in comp]
    pd.DataFrame(rows).to_csv(OUT / "encoders_typed_paired.csv", index=False)
    with open(OUT / "encoders_typed_tables.json", "w") as f:
        json.dump({**t, "test_sizes_per_fold": sizes}, f, indent=1)
    print(f"written {OUT / 'encoders_typed_tables.json'} and three CSV files")


if __name__ == "__main__":
    main()
