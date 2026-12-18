"""Checks for scripts/pgexplainer_fidelity.py.

equivalence  One fold-run with the PyG RGCNConv path (``fast_rgcn: false``, set in memory; the config file
             is not edited). The same trained model is explained twice with the same seed, the same
             training nodes and order, and the same 2-hop subgraphs:
               (a) the PGExplainer of this repository (pgexplainer_fidelity.py, model's edge_mask interface),
               (b) PyG's own torch_geometric.explain.PGExplainer through torch_geometric.explain.Explainer,
                   on a thin PyG module that holds the model's own conv1 / conv2 / classifier.
             PyG's explain hook needs one message per edge per layer call. RGCNConv calls propagate once per
             relation, so the hook is first tried on RGCNConv as it is (result recorded); if it fails, the
             reference uses PyG's FastRGCNConv with the same weight, root and bias tensors (one propagate over
             all edges; the same layer function, checked on the logits). PyG 2.7.0 stores a class's generic
             propagate the first time the class is instantiated; a FastRGCNConv created after an RGCNConv
             inherits RGCNConv's generated propagate and its explain hook raises a TypeError. One throw-away
             FastRGCNConv is therefore created at import time, before any RGCNConv exists.
             Reported: max |mask difference| and top-1/3/5 agreement of the allowed sample edges per sample.
timing       One process, one thread, seed 0 / fold 1 (as scripts/gnnexplainer_timing.py): Stage 2 (heads),
             PGExplainer subgraphs + training, explanation of all 960 samples, and GNNExplainer on every
             8th sample (extrapolated), all in the same process so that the ratios share one machine state.

Usage: python scripts/pgexplainer_checks.py equivalence [--train-nodes N] | timing
Output: outputs/baselines/pgexplainer/equivalence_check.json, timing.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.nn import FastRGCNConv

FastRGCNConv(1, 1, 1)             # see the module docstring: must exist before the first RGCNConv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import pgexplainer_fidelity as pg  # noqa: E402
from rexgnn.config import load_config, resolve  # noqa: E402
from rexgnn.cv import get_split, load_splits, model_seed, stage1_train_encoder, stage2_explain  # noqa: E402
from rexgnn.data import load_graph  # noqa: E402
from rexgnn.explain import explanation_index  # noqa: E402

OUT = ROOT / "outputs" / "baselines" / "pgexplainer"
SEED, FOLD = 0, 1


class PyGModel(torch.nn.Module):
    """The baseline as a plain PyG model: forward(x, edge_index, edge_type) -> logits (eval mode, no dropout)."""

    def __init__(self, conv1, conv2, classifier):
        super().__init__()
        self.conv1, self.conv2, self.classifier = conv1, conv2, classifier

    def forward(self, x, edge_index, edge_type):
        x = F.relu(self.conv1(x, edge_index, edge_type))
        x = F.relu(self.conv2(x, edge_index, edge_type))
        return self.classifier(x)


def as_fast_conv(conv):
    """PyG FastRGCNConv sharing the parameters of an RGCNConv."""
    fast = FastRGCNConv(conv.in_channels_l, conv.out_channels, conv.num_relations)
    fast.weight, fast.root, fast.bias = conv.weight, conv.root, conv.bias
    return fast


def setup(fast_rgcn: bool):
    torch.set_num_threads(1)
    cfg = load_config(ROOT / "config" / "default.yaml")
    cfg["model"]["fast_rgcn"] = fast_rgcn
    g = load_graph("D1", str(resolve(cfg["datasets"]["D1"]["path"])))
    split, ms = get_split(load_splits(cfg)["D1"], FOLD), model_seed(SEED, FOLD)
    return cfg, g, split, ms, explanation_index(g, cfg["explanation"])


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)


def equivalence(n_train: int | None, n_compare: int) -> None:
    from torch_geometric.explain import Explainer
    from torch_geometric.explain import PGExplainer as PyGPGExplainer
    cfg, g, split, ms, index = setup(fast_rgcn=False)
    t0 = time.time()
    cache = OUT / f"equivalence_model_s{SEED}_f{FOLD}.pt"      # the trained PyG-path baseline, kept for later runs
    if cache.exists():
        from rexgnn.models import build_model
        model = build_model("rgcn", g, cfg)
        saved = torch.load(cache, weights_only=True)
        model.load_state_dict(saved["state"])
        base = {"accuracy": saved["accuracy"]}
    else:
        model, base, preds = stage1_train_encoder(g, split, "rgcn", ms, cfg)
        OUT.mkdir(parents=True, exist_ok=True)
        torch.save({"state": model.state_dict(), "accuracy": base["accuracy"]}, cache)
    assert model.fast_index is None
    freeze(model)
    t1 = time.time()
    train_nodes = [int(g.sample_global[i]) for i in split["train"]][:n_train]
    rng = np.random.default_rng(12345)
    compare_nodes = sorted(int(s) for s in rng.choice(g.sample_global.numpy()[split["test"]], n_compare, replace=False))
    sgs = {s: pg.build_subgraph(model, g, s) for s in sorted(set(train_nodes) | set(compare_nodes))}

    def pyg_explainer(net):
        torch.manual_seed(ms)
        algo = PyGPGExplainer(epochs=pg.EPOCHS, lr=pg.LR)
        return algo, Explainer(model=net, algorithm=algo, explanation_type="phenomenon", edge_mask_type="object",
                               model_config=dict(mode="multiclass_classification", task_level="node", return_type="raw"))

    def args(sg):
        x = model.node_emb.weight[sg.subset]
        return x, sg.edge_index, {"edge_type": sg.edge_type}

    # (0) can PyG's hook run on RGCNConv as it is?
    native = PyGModel(model.conv1, model.conv2, model.classifier).eval()
    sg0 = sgs[train_nodes[0]]
    x, ei, kw = args(sg0)
    with torch.no_grad():
        target0 = native(x, ei, **kw).argmax(-1)
    algo, _ = pyg_explainer(native)
    try:
        algo.train(0, native, x, ei, target=target0, index=sg0.t, **kw)
        rgcnconv_hook = "runs"
    except Exception as exc:                                           # recorded, then FastRGCNConv is used
        rgcnconv_hook = f"fails: {type(exc).__name__}: {exc}"[:300]
    from torch_geometric.explain.algorithm.utils import clear_masks
    clear_masks(native)

    if rgcnconv_hook == "runs":
        ref_net, ref_layer = native, "RGCNConv"
    else:
        ref_net = PyGModel(as_fast_conv(model.conv1), as_fast_conv(model.conv2), model.classifier).eval()
        ref_layer = "FastRGCNConv (same weight, root and bias tensors as the model's RGCNConv)"
    logit_diff = 0.0
    with torch.no_grad():
        for s in compare_nodes:
            x, ei, kw = args(sgs[s])
            logit_diff = max(logit_diff, float((ref_net(x, ei, **kw) - pg.sub_forward(model, sgs[s])[0]).abs().max()))

    # (a) ours
    t2 = time.time()
    ours, hist_ours = pg.train_pgexplainer(model, [sgs[s] for s in train_nodes], ms)
    t3 = time.time()

    # (b) PyG
    algo, explainer = pyg_explainer(ref_net)
    targets = {}
    with torch.no_grad():
        for s, sg in sgs.items():
            x, ei, kw = args(sg)
            targets[s] = ref_net(x, ei, **kw).argmax(-1)
    hist_pyg = []
    for epoch in range(pg.EPOCHS):
        losses = []
        for s in train_nodes:
            x, ei, kw = args(sgs[s])
            losses.append(algo.train(epoch, ref_net, x, ei, target=targets[s], index=sgs[s].t, **kw))
        hist_pyg.append(float(np.mean(losses)))
    t4 = time.time()

    rev, rows = index["reverse_of"], []
    for s in compare_nodes:
        sg = sgs[s]
        x, ei, kw = args(sg)
        m_ours = ours.explain(sg)
        m_pyg = explainer(x, ei, target=targets[s], index=sg.t, **kw).edge_mask
        with torch.no_grad():                                   # the logits behind the two masks
            l_ours = ours.mlp(ours.inputs(sg)).view(-1)
            l_pyg = algo.mlp(algo._get_inputs(algo._get_embeddings(ref_net, x, ei, **kw), ei, sg.t)).view(-1)
        row = {"sample": s, "n_edges": int(ei.size(1)), "max_abs_mask_diff": float((m_ours - m_pyg).abs().max()),
               "mask_range_ours": [float(m_ours.min()), float(m_ours.max())],
               "max_abs_mlp_logit_diff": float((l_ours - l_pyg).abs().max()),
               "mlp_logit_range_ours": [float(l_ours.min()), float(l_ours.max())]}
        allowed = index["sample_edges"][s]
        for name, m in (("ours", m_ours), ("pyg", m_pyg)):
            val = dict(zip(sg.gids.tolist(), m.tolist()))
            z = np.array([val.get(int(e), 0.0) + (val.get(int(rev[e]), 0.0) if rev[e] >= 0 else 0.0) for e in allowed])
            row["order_" + name] = np.argsort(-z, kind="stable").tolist()
        for k in (1, 3, 5):
            row[f"top{k}_same_edges"] = set(row["order_ours"][:k]) == set(row["order_pyg"][:k])
            row[f"top{k}_same_order"] = row["order_ours"][:k] == row["order_pyg"][:k]
        row["n_allowed_edges"] = len(allowed)
        del row["order_ours"], row["order_pyg"]
        rows.append(row)
    weights = [float((a - b).abs().max()) for a, b in zip(ours.mlp.parameters(), algo.mlp.parameters())]
    res = {"seed": SEED, "fold": FOLD, "model_seed": ms, "fast_rgcn": False, "baseline_accuracy": base["accuracy"],
           "pyg_hook_on_RGCNConv": rgcnconv_hook, "pyg_reference_layer": ref_layer,
           "max_abs_logit_diff_reference_vs_model": logit_diff,
           "epochs": pg.EPOCHS, "n_train_nodes": len(train_nodes), "train_steps": pg.EPOCHS * len(train_nodes),
           "n_compared_samples": len(rows),
           "max_abs_mask_diff": max(r["max_abs_mask_diff"] for r in rows),
           "max_abs_mlp_logit_diff": max(r["max_abs_mlp_logit_diff"] for r in rows),
           "max_abs_mlp_parameter_diff": max(weights),
           "max_abs_epoch_loss_diff": float(np.abs(np.array(hist_ours) - np.array(hist_pyg)).max()),
           "epoch_loss_first_last": {"ours": [hist_ours[0], hist_ours[-1]], "pyg": [hist_pyg[0], hist_pyg[-1]]},
           **{f"top{k}_same_edges_all_samples": all(r[f"top{k}_same_edges"] for r in rows) for k in (1, 3, 5)},
           **{f"top{k}_same_order_all_samples": all(r[f"top{k}_same_order"] for r in rows) for k in (1, 3, 5)},
           "samples": rows,
           "seconds": {"stage1": round(t1 - t0, 1), "ours_train": round(t3 - t2, 1), "pyg_train": round(t4 - t3, 1)}}
    OUT.mkdir(parents=True, exist_ok=True)
    name = "equivalence_check.json" if n_train is None else f"equivalence_check_{len(train_nodes)}nodes.json"
    json.dump(res, open(OUT / name, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "samples"}, indent=1))


def timing() -> None:
    cfg, g, split, ms, index = setup(fast_rgcn=True)
    t0 = time.time()
    model, _, _ = stage1_train_encoder(g, split, "rgcn", ms, cfg)
    t1 = time.time()
    stage2_explain(g, model, split, ms, cfg, index)                    # heads: training + scores + fidelity
    t2 = time.time()
    freeze(model)
    t3 = time.time()
    sgs = {int(s): pg.build_subgraph(model, g, int(s)) for s in sorted(index["sample_edges"])}
    t4 = time.time()
    explainer, _ = pg.train_pgexplainer(model, [sgs[int(g.sample_global[i])] for i in split["train"]], ms)
    t5 = time.time()
    masks = {s: (sg.gids, explainer.explain(sg)) for s, sg in sgs.items()}
    pg.edge_scores(g, index, masks)
    t6 = time.time()
    # GNNExplainer in the same process, as scripts/gnnexplainer_timing.py: every 8th sample, extrapolated to all
    from gnnexplainer_fidelity import explain_node
    gen, nodes = torch.Generator().manual_seed(ms), sorted(index["sample_edges"])[::8]
    t7 = time.time()
    for s in nodes:
        explain_node(model, g, int(s), gen)
    gnnx_s = (time.time() - t7) / len(nodes) * len(index["sample_edges"])
    gx = json.load(open(ROOT / "outputs" / "baselines" / "timing_heads_gnnexplainer.json"))
    res = {"seed": SEED, "fold": FOLD, "threads": torch.get_num_threads(), "stage1_s": round(t1 - t0, 1),
           "stage2_heads_s": round(t2 - t1, 1), "pg_subgraphs_and_embeddings_s": round(t4 - t3, 1),
           "pg_train_s": round(t5 - t4, 1), "pg_explain_960_s": round(t6 - t5, 1),
           "pg_total_s": round(t6 - t3, 1), "n_train_nodes": len(split["train"]),
           "train_steps": pg.EPOCHS * len(split["train"]),
           "gnnexplainer_samples_timed": len(nodes), "gnnexplainer_extrapolated_s": round(gnnx_s, 1),
           "earlier_run (outputs/baselines/timing_heads_gnnexplainer.json)": {"heads_s": gx["stage2_heads_s"],
                                                              "gnnexplainer_s": gx["gnnx_extrapolated_min_per_fold_run"] * 60}}
    res["ratio_pg_to_heads"] = (t6 - t3) / (t2 - t1)
    res["ratio_gnnexplainer_to_heads"] = gnnx_s / (t2 - t1)
    res["ratio_gnnexplainer_to_pg"] = gnnx_s / (t6 - t3)
    json.dump(res, open(OUT / "timing.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("equivalence", "timing"))
    ap.add_argument("--train-nodes", type=int, default=None, help="equivalence: use only the first N nodes of S_tr")
    ap.add_argument("--compare", type=int, default=10)
    a = ap.parse_args()
    equivalence(a.train_nodes, a.compare) if a.what == "equivalence" else timing()
