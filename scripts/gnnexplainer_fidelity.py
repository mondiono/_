"""Fidelity@k of GNNExplainer (Ying et al., 2019) for the baseline R-GCN (paper, Fig. 2 and Sect. 6.3).

For every fold-run the baseline is retrained exactly as in the pipeline (same split and seed)
and all three rankings (trained explainer heads, GNNExplainer, random) are evaluated on this
model. The script reports whether the retrained model reproduces the stored test predictions
(flag reproduces_stored_run); across platforms, floating-point differences can change a few predictions. GNNExplainer then explains the model's
prediction for every sample exactly as PyG 2.7.0 does with its defaults: 100 epochs, Adam
(lr 0.01), edge-size coefficient 0.005 (sum), edge-entropy coefficient 1.0, hard mask from the
first epoch. It runs on the exact
2-hop computation subgraph of the sample, which gives the same logits as the full graph.
PyG is thus applied to the subgraph: the initial mask scale uses the number of subgraph nodes.
An allowed edge e of sample s (performedTechnique / executedIn) is scored by the mask of s's
explanation on e plus the mask on its reverse edge. Fidelity@k then uses the same keep-top-k
masking as the trained explainer and the random ranking (rexgnn.explain.fidelity_at_k).

One call handles one fold-run. GNNExplainer runs once per sample; the masks give two edge scores: z_fid (the
allowed edges of the sample, for fidelity@k) and z_rul (also the allowed edges of the processes the sample runs,
maximum over samples, for the rules; see scripts/gnnexplainer_rules.py). The masks are drawn from
torch.Generator().manual_seed(model_seed) in sorted sample order. Stage 1, Stage 2 (heads) and GNNExplainer are
timed separately. The result file also holds the rules selected from both rankings by the Stage 3 call of the pipeline.

Usage: python scripts/gnnexplainer_fidelity.py --job 0_1        (seed_fold; skips the job if its result file exists)
Output: outputs/baselines/gnnexplainer/res_s{seed}_f{fold}.json and z_s{seed}_f{fold}.npz (z_fid, z_rul)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import k_hop_subgraph

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gnnexplainer_rules import summary  # noqa: E402
from rexgnn.config import load_config  # noqa: E402
from rexgnn.cv import get_split, load_splits, model_seed, stage1_train_encoder, stage2_explain, stage3_rules  # noqa: E402
from rexgnn.data import load_graph  # noqa: E402
from rexgnn.explain import explain_all, explanation_index, fidelity_at_k  # noqa: E402
from rexgnn.models import build_fast_rgcn_index, fast_rgcn  # noqa: E402

EPOCHS, LR, C_SIZE, C_ENT, EPS = 100, 0.01, 0.005, 1.0, 1e-15
OUT = ROOT / "outputs" / "baselines" / "gnnexplainer"


def sub_forward(model, subset, sub_index, edge_mask=None):
    x = model.node_emb.weight[subset]
    x = F.relu(fast_rgcn(model.conv1, x, sub_index, edge_mask))
    x = F.relu(fast_rgcn(model.conv2, x, sub_index, edge_mask))
    return model.classifier(x)


def explain_node(model, graph, node: int, gen: torch.Generator):
    """GNNExplainer for one node, following torch_geometric.explain.algorithm.GNNExplainer (PyG 2.7.0):
    epoch 1 uses the prediction loss only and defines the hard mask (edges with a non-zero gradient);
    later epochs add the size and entropy penalties on the hard-masked edges. Returns global edge ids
    of the node's 2-hop subgraph and their final mask values (sigmoid * hard mask)."""
    subset, ei, mapping, emask = k_hop_subgraph(node, 2, graph.edge_index, relabel_nodes=True,
                                                num_nodes=graph.num_nodes)
    gids = emask.nonzero().squeeze(1)
    idx = build_fast_rgcn_index(ei, graph.edge_type[emask], len(subset))
    t = int(mapping[0])
    with torch.no_grad():
        target = sub_forward(model, subset, idx)[t].argmax()
    std = torch.nn.init.calculate_gain("relu") * math.sqrt(2.0 / (2 * len(subset)))
    param = torch.nn.Parameter(torch.randn(ei.size(1), generator=gen) * std)
    opt = torch.optim.Adam([param], lr=LR)
    hard = None
    for i in range(EPOCHS):
        opt.zero_grad()
        loss = F.cross_entropy(sub_forward(model, subset, idx, param.sigmoid())[t].unsqueeze(0),
                               target.unsqueeze(0))
        if hard is not None:
            m = param[hard].sigmoid()
            ent = -m * torch.log(m + EPS) - (1 - m) * torch.log(1 - m + EPS)
            loss = loss + C_SIZE * m.sum() + C_ENT * ent.mean()
        loss.backward()
        opt.step()
        if i == 0:
            hard = param.grad != 0.0          # edges that can influence the prediction
    with torch.no_grad():
        return gids, param.sigmoid() * hard


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--short-run", default=None, metavar="DIR", help="explain only 3 samples and write to DIR (check that the script runs)")
    a = ap.parse_args()
    seed, fold = map(int, a.job.split("_"))
    out = Path(a.short_run) if a.short_run else OUT
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"res_s{seed}_f{fold}.json"
    if path.exists():
        print("skip", a.job)
        return
    torch.set_num_threads(1)
    cfg = load_config(ROOT / "config" / "default.yaml")
    g = load_graph("D1", str(ROOT / "data" / "dataset_1000_v1_kg.pt"))
    split, ms = get_split(load_splits(cfg)["D1"], fold), model_seed(seed, fold)
    index = explanation_index(g, cfg["explanation"])
    rev = index["reverse_of"]
    stored = json.load(open(ROOT / "outputs" / "runs" / "pipeline" / f"D1_s{seed}_f{fold}.json"))

    t0 = time.time()
    model, base, preds = stage1_train_encoder(g, split, "rgcn", ms, cfg)
    t1 = time.time()
    st2 = stage2_explain(g, model, split, ms, cfg, index)
    t2 = time.time()
    heads = summary(stage3_rules(g, st2["conditions"]["trained"], preds, split, cfg))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    z_fid = np.full(g.num_edges, -1.0)     # fidelity@k: sample edges only
    z_rul = np.full(g.num_edges, -1.0)     # rules: sample + process edges, maximum over samples
    gen = torch.Generator().manual_seed(ms)

    def put(e: int, val: dict) -> None:
        r = int(rev[e])
        z_rul[e] = max(z_rul[e], val.get(int(e), 0.0) + (val.get(r, 0.0) if r >= 0 else 0.0))

    t3 = time.time()
    items = sorted(index["sample_edges"].items())
    for s_global, edges in (items[:3] if a.short_run else items):
        gids, m = explain_node(model, g, int(s_global), gen)
        val = dict(zip(gids.tolist(), m.tolist()))
        for e in edges:
            r = int(rev[e])
            z_fid[e] = val.get(int(e), 0.0) + (val.get(r, 0.0) if r >= 0 else 0.0)
            put(e, val)
            for pe in index["process_edges"].get(int(g.dst[e]), []):
                put(pe, val)
    t4 = time.time()

    fid = {}
    for k in cfg["explainer"]["fidelity_k"]:
        fid[str(k)] = {"gnnexplainer": fidelity_at_k(model, g, index, z_fid, split["test"], k),
                       "random": st2["fidelity"][str(k)]["random"],
                       "trained": st2["fidelity"][str(k)]["trained"]}
    _, conds = explain_all(g, torch.as_tensor(z_rul), index, cfg["explanation"])
    gx = summary(stage3_rules(g, conds, preds, split, cfg))
    res = {
        "seed": seed, "fold": fold, "model_seed": ms,
        "baseline": {k: base[k] for k in ("accuracy", "precision", "recall", "fp_rate", "f1", "best_epoch")},
        "reproduces_stored_run": list(map(int, preds[split["test"]])) == list(map(int, stored["baseline_test_preds"])),
        "n_test_pred_diff": int(np.sum(preds[split["test"]] != np.array(stored["baseline_test_preds"]))),
        "stored_fidelity": stored["fidelity"],
        "fidelity": fid, "heads": heads, "gnnexplainer": gx,
        "stored_heads_selected": {s: [list(stored["rules"]["trained"]["pool"][i]["pattern"])
                                      for i in stored["rules"]["trained"]["selected"][s]]
                                  for s in stored["rules"]["trained"]["selected"]},
        "seconds": {"stage1": round(t1 - t0, 1), "stage2_heads": round(t2 - t1, 1),
                    "gnnexplainer": round(t4 - t3, 1), "total": round(time.time() - t0, 1)},
        "threads": torch.get_num_threads(),
    }
    np.savez_compressed(out / f"z_s{seed}_f{fold}.npz", z_fid=z_fid, z_rul=z_rul)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
    print(a.job, json.dumps(res["seconds"]), flush=True)


if __name__ == "__main__":
    main()
