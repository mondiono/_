"""Check 8: sanity ranges for the stored full-mode results."""
from pathlib import Path

import numpy as np

from rexgnn.report import load_pipelines, load_stage1, rex_frame


def test_d1_baseline_accuracy(cfg):
    s1 = load_stage1(cfg["out_dir"])
    acc = s1[(s1.dataset == "D1") & (s1.encoder == "rgcn")].accuracy
    assert len(acc) == 15
    assert abs(acc.mean() - 0.87) <= 0.03, acc.mean()


def test_d1_rex_accuracy_near_reference(cfg):
    rex = rex_frame(load_pipelines(cfg["out_dir"]))
    for v in ("greedy_trained", "beam_trained"):
        m = rex[rex.variant == v].accuracy.mean()
        assert abs(m - 0.875) <= 0.03, (v, m)
