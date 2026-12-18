"""Uncontended wall-clock timing (one process, one thread) for seed 0 / fold 1: Stage 2 (heads) in full,
and GNNExplainer on every 8th sample (sorted order), extrapolated to all samples.
scripts/pgexplainer_checks.py timing repeats this measurement together with PGExplainer and reads this file.

Usage: python scripts/gnnexplainer_timing.py
Output: outputs/baselines/timing_heads_gnnexplainer.json"""
import json, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from gnnexplainer_fidelity import explain_node
from rexgnn.config import load_config
from rexgnn.cv import get_split, load_splits, model_seed, stage1_train_encoder, stage2_explain
from rexgnn.data import load_graph
from rexgnn.explain import explanation_index
torch.set_num_threads(1)
cfg = load_config(ROOT / "config/default.yaml"); g = load_graph("D1", str(ROOT / "data/dataset_1000_v1_kg.pt"))
split, ms = get_split(load_splits(cfg)["D1"], 1), model_seed(0, 1); index = explanation_index(g, cfg["explanation"])
t0 = time.time(); model, _, _ = stage1_train_encoder(g, split, "rgcn", ms, cfg); t1 = time.time()
stage2_explain(g, model, split, ms, cfg, index); t2 = time.time()
model.eval(); [p.requires_grad_(False) for p in model.parameters()]
gen = torch.Generator().manual_seed(ms); nodes = sorted(index["sample_edges"])[::8]
t3 = time.time()
for s in nodes: explain_node(model, g, int(s), gen)
t4 = time.time()
res = {"stage1_s": round(t1 - t0, 1), "stage2_heads_s": round(t2 - t1, 1), "gnnx_samples_timed": len(nodes),
       "gnnx_s_per_sample": (t4 - t3) / len(nodes), "gnnx_extrapolated_min_per_fold_run": (t4 - t3) / len(nodes) * len(index["sample_edges"]) / 60}
res["ratio_gnnx_to_heads"] = res["gnnx_extrapolated_min_per_fold_run"] * 60 / res["stage2_heads_s"]
json.dump(res, open(ROOT / "outputs/baselines/timing_heads_gnnexplainer.json", "w"), indent=1); print(res)
