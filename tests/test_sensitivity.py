"""Stage 5 checks: the lambda sweep's end points reproduce the stored Stage 1 and Stage 4 runs.

lambda = 0   -> the stored baseline R-GCN (same metrics, best epoch, test predictions). Weights may differ
                only in the explainer heads: with lambda = 0 they receive zero gradients, but Adam's weight
                decay still moves them (the baseline never puts them in the loss, so Adam skips them).
                The heads do not feed the classifier, so predictions cannot depend on them.
lambda = 0.05 -> the stored REx-Beam (trained heads) run, bit for bit.
"""
import json

import numpy as np
import torch

from rexgnn.cv import (get_split, load_splits, model_seed, pipeline_path, prepare_rules, read_json,
                       stage1_train_encoder, stage5_sensitivity, stored_rules, with_lambda)
from rexgnn.report import METRICS
from rexgnn.train import train_model

SEED, FOLD = 0, 1
HEAD_PREFIXES = ("node_scorer", "edge_scorer")


def roundtrip(obj):
    return json.loads(json.dumps(obj))


def setup(cfg, d1):
    split = get_split(load_splits(cfg)["D1"], FOLD)
    return split, read_json(pipeline_path(cfg["out_dir"], "D1", SEED, FOLD))


def test_lambda_zero_reproduces_baseline(cfg, d1):
    split, stored = setup(cfg, d1)
    rec = roundtrip(stage5_sensitivity(d1, split, stored, SEED, 0.0, cfg))
    for m in METRICS + ["best_epoch", "epochs_run", "best_val_loss"]:
        assert rec[m] == stored["baseline"][m], m
    assert rec["test_preds"] == stored["baseline_test_preds"]
    # RSR of the lambda = 0 model equals the stored baseline RSR on the same Beam rules
    assert rec["rsr"] == stored["baseline_rsr"]["beam_trained"]

    # weights: identical except the explainer heads (zero gradient + weight decay)
    s = model_seed(SEED, FOLD)
    base, _ = train_model(d1, split, "rgcn", s, cfg)
    packed, _ = prepare_rules(d1, stored_rules(stored, "beam"), cfg)
    lam0, _ = train_model(d1, split, "rgcn", s, with_lambda(cfg, 0.0), rules=packed)
    a, b = base.state_dict(), lam0.state_dict()
    assert a.keys() == b.keys()
    differing = [k for k in a if not torch.equal(a[k], b[k])]
    assert all(k.startswith(HEAD_PREFIXES) for k in differing), differing
    assert differing, "heads expected to move under weight decay"
    # same predictions as the stored baseline, also from the re-trained baseline
    _, _, preds = stage1_train_encoder(d1, split, "rgcn", s, cfg)
    assert preds[split["test"]].tolist() == stored["baseline_test_preds"]


def test_lambda_default_reproduces_rex_beam(cfg, d1):
    split, stored = setup(cfg, d1)
    lam = cfg["rex"]["lambda_rule"]
    assert lam == cfg["rex"]["lambda_expl"] and lam in cfg["sensitivity"]["lambdas"]
    rec = roundtrip(stage5_sensitivity(d1, split, stored, SEED, lam, cfg))
    ref = stored["rex"]["beam_trained"]
    for k, v in ref.items():
        if k == "train_seconds":
            continue
        assert rec[k] == v, k
    assert np.array_equal(rec["test_labels"], stored["test_labels"])
