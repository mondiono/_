"""Check 2: flipping every outer-test label of a fold changes nothing upstream of the test metrics."""
import numpy as np
import torch

from rexgnn.cv import STRATEGIES, get_split, load_splits, run_stages_1_to_3
from rexgnn.data import with_labels


def selected_patterns(stage3: dict) -> dict:
    return {s: [tuple(stage3["pool"][i]["pattern"]) for i in stage3["selected"][s]] for s in STRATEGIES}


def test_flipped_test_labels_give_identical_rules_and_weights(cfg, d1):
    # untrained-head ablation on, so both explanation variants are checked
    cfg = {**cfg, "explainer": {**cfg["explainer"], "run_untrained_ablation": True}}
    split = get_split(load_splits(cfg)["D1"], 1)          # fixed split (from the true labels)
    model_a, base_a, _, s2_a, s3_a = run_stages_1_to_3(d1, split, 0, cfg)

    flipped = d1.labels.copy()
    flipped[split["test"]] = 1 - flipped[split["test"]]
    model_b, base_b, _, s2_b, s3_b = run_stages_1_to_3(with_labels(d1, flipped), split, 0, cfg)

    # baseline weights (and the trained explainer heads) are bit-identical
    sa, sb = model_a.state_dict(), model_b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    # explanations and the Top-K / Greedy / Beam rule lists are identical, for both head variants
    assert s2_a["conditions"] == s2_b["conditions"]
    for heads in ("trained", "untrained"):
        assert s3_a[heads]["pool"] and selected_patterns(s3_a[heads]) == selected_patterns(s3_b[heads])
        for s in STRATEGIES:
            assert s3_a[heads]["selected"][s] == s3_b[heads]["selected"][s]
    # ... while the test metric does change (it is the only place test labels are read)
    assert base_a["accuracy"] != base_b["accuracy"]
    assert np.isclose(base_a["accuracy"] + base_b["accuracy"], 1.0)
