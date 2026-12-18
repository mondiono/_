"""Check 1: inner-train, inner-val and outer-test are disjoint and cover every fold."""
import json
from pathlib import Path

import numpy as np

from rexgnn.cv import make_splits


def check(splits, n):
    tests = []
    for s in splits:
        tr, va, te = set(s["train"]), set(s["val"]), set(s["test"])
        assert not (tr & va) and not (tr & te) and not (va & te)
        assert tr | va | te == set(range(n))
        tests.append(te)
    # the outer test folds partition the samples
    assert set().union(*tests) == set(range(n))
    assert sum(len(t) for t in tests) == n


def test_splits_disjoint_and_cover(cfg, d1, pe_typed):
    for g in (d1, pe_typed):
        check(make_splits(g.labels, cfg), g.n_samples)


def test_saved_splits_match(cfg, d1, pe_typed):
    root = Path(cfg["out_dir"]).parent
    saved = {"D1": json.loads((root / "outputs" / "splits.json").read_text())["D1"],
             "PE": json.loads((root / "outputs_pe" / "splits.json").read_text())["PE"]}
    for name, g in (("D1", d1), ("PE", pe_typed)):
        assert saved[name] == make_splits(g.labels, cfg)
        check(saved[name], g.n_samples)


def test_splits_are_stratified(cfg, d1):
    for s in make_splits(d1.labels, cfg):
        share = d1.labels[np.array(s["test"])].mean()
        assert abs(share - d1.labels.mean()) < 0.01
