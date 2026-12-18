"""Check 3: running a fold-run again from scratch reproduces the stored results bit for bit."""
import json
from pathlib import Path

from rexgnn.config import load_config, resolve
from rexgnn.data import load_graph

from rexgnn.cv import get_split, load_splits, model_seed, pipeline_path, read_json, run_pipeline, stage1_path, stage1_train_encoder
from rexgnn.report import METRICS


def roundtrip(obj):
    return json.loads(json.dumps(obj))


def test_pipeline_fold_run_is_bit_identical(cfg, d1):
    """The stored runs include the untrained-head ablation, so it is switched on here to compare everything."""
    cfg = {**cfg, "explainer": {**cfg["explainer"], "run_untrained_ablation": True}}
    stored = read_json(pipeline_path(cfg["out_dir"], "D1", 0, 1))
    split = get_split(load_splits(cfg)["D1"], 1)
    new = roundtrip(run_pipeline(d1, split, 0, cfg))
    assert new["baseline"] | {"train_seconds": 0} == stored["baseline"] | {"train_seconds": 0}
    assert new["fidelity"] == stored["fidelity"]
    for heads in ("trained", "untrained"):
        assert new["rules"][heads]["pool"] == stored["rules"][heads]["pool"]
        assert new["rules"][heads]["selected"] == stored["rules"][heads]["selected"]
    for v, rec in stored["rex"].items():
        assert new["rex"][v]["rules"] == rec["rules"]
        for m in METRICS + ["best_epoch", "epochs_run", "best_val_loss"]:
            assert new["rex"][v][m] == rec[m], (v, m)
        assert new["rex"][v]["test_preds"] == rec["test_preds"]


def test_encoder_fold_run_is_bit_identical():
    """Stage 1 of RGAT on the typed PE Malware graph (config/pe_malware.yaml)."""
    cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "pe_malware.yaml", mode="full")
    graph = load_graph("PE", str(resolve(cfg["datasets"]["PE"]["path"])))
    stored = read_json(stage1_path(cfg["out_dir"], "PE", "rgat", 0, 1))
    split = get_split(load_splits(cfg)["PE"], 1)
    _, res, preds = stage1_train_encoder(graph, split, "rgat", model_seed(0, 1), cfg)
    for m in METRICS + ["best_epoch", "epochs_run", "best_val_loss"]:
        assert roundtrip(res[m]) == stored[m], m
    assert preds[split["test"]].tolist() == stored["test_preds"]
