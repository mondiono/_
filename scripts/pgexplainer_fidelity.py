"""PGExplainer (Luo et al., 2020) as a second explainer baseline: fidelity@k (Table 3) and rules (Table 4).

The implementation follows torch_geometric/explain/algorithm/pg_explainer.py of PyG 2.7.0 line by line
(line numbers below refer to that file), for a node-level task with ``explanation_type="phenomenon"``
and the model's own predicted class as target (no ground-truth labels):

  MLP          Sequential(Linear(-1, 64), ReLU(), Linear(64, 1)) with torch_geometric.nn.Linear   (83-87)
  optimiser    Adam on the MLP, lr = 0.003                                                         (77, 88)
  epochs       30; PyG has no default (77), 30 is the value of its docstring example               (39, 46)
  MLP input    [emb[src], emb[dst], emb[target]] for every edge; no relation type                  (426-432)
  embeddings   output of the last MessagePassing layer (conv2, before ReLU), eval mode             (388)
  training     one Adam step per (epoch, node): loss = CE(masked logits[target], predicted class)
               + 0.05 * sum(m) + 1.0 * mean(H(0.99 m + 0.005)), m = sigmoid(sampled mask)
               on the hard-masked edges                                                (63-68, 170-218, 503-516)
  sampling     eps = (1 - 2 * 0.01) * U(0, 1) + 0.01; mask = (log eps - log(1 - eps) + logit) / temperature;
               the model multiplies each message by sigmoid(mask)                                  (459-463, 198)
  temperature  5.0 * (2.0 / 5.0) ** (epoch / epochs)                                               (455-457)
  hard mask    edges of the 2-hop subgraph of the target (ExplainerAlgorithm._get_hard_masks)      (203-205, 319)
  explanation  sigmoid(MLP logit), no noise and no temperature; 0 outside the hard mask            (322-326)

The R-GCN of this repository is not a PyG MessagePassing model on its fast path, so PyG's class cannot hook into it; the
model's ``edge_mask`` argument (a multiplier per message) takes the place of PyG's
``set_masks(..., apply_sigmoid=True)``. As for GNNExplainer, PyG is applied to the exact 2-hop computation
subgraph of each sample (same logits as on the full graph), so the embeddings are those of the subgraph
(``--embeddings full`` uses the full-graph embeddings of the same nodes instead; see the report).
The embeddings of a sample are computed once and reused in every epoch (the model is frozen, PyG
recomputes the same values in every step).

Protocol: per fold-run the baseline is retrained exactly as in the pipeline (same split and seed). The MLP
is trained once on the samples of S_tr (their predicted classes; order of ``split["train"]``; global seed
``model_seed(seed, fold)``). Every sample (all 960) is then explained on its 2-hop subgraph. An allowed edge e
of sample s is scored by the mask on e plus the mask on its reverse edge, as for GNNExplainer.
Fidelity@k uses rexgnn.explain.fidelity_at_k on S_te; Stage 3 (rules) is the pipeline's stage3_rules.
No test label is used by the explainer, its training or its rankings.

Usage:
    python scripts/pgexplainer_fidelity.py --jobs 0_1 0_2 ...        (jobs are seed_fold pairs)
Results: outputs/baselines/pgexplainer/res_s{seed}_f{fold}.json and z_s{seed}_f{fold}.npz (z_fid, z_rul as for
GNNExplainer; z_fid64, z_rul64: the same scores with the final sigmoid evaluated in float64, reported
separately as "pgexplainer_float64", because many float32 masks are exactly 0 and then tie).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn import ReLU, Sequential
from torch_geometric.nn import Linear
from torch_geometric.utils import k_hop_subgraph

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from gnnexplainer_rules import summary  # noqa: E402
from rexgnn.config import load_config, resolve  # noqa: E402
from rexgnn.cv import get_split, load_splits, model_seed, stage1_train_encoder, stage2_explain, stage3_rules  # noqa: E402
from rexgnn.data import load_graph  # noqa: E402
from rexgnn.explain import explain_all, explanation_index, fidelity_at_k  # noqa: E402
from rexgnn.models import build_fast_rgcn_index, fast_rgcn, rgcn_reference  # noqa: E402

# PyG 2.7.0 values; see the module docstring for the source lines
EPOCHS, LR, HIDDEN = 30, 0.003, 64
EDGE_SIZE, EDGE_ENT, TEMP, BIAS = 0.05, 1.0, (5.0, 2.0), 0.01
NUM_HOPS = 2                                   # number of message-passing layers (ExplainerAlgorithm._num_hops)


@dataclass
class SubGraph:
    """The 2-hop computation subgraph of one node, with what PGExplainer needs on it."""
    subset: torch.Tensor          # global node ids
    edge_index: torch.Tensor      # relabelled
    edge_type: torch.Tensor
    gids: torch.Tensor            # global edge ids
    t: int                        # position of the node in ``subset``
    fast: object                  # FastRGCNIndex or None (PyG RGCNConv path)
    hard: torch.Tensor = None     # hard edge mask (PyG _get_hard_masks on the subgraph)
    emb: torch.Tensor = None      # embeddings used as MLP input
    target: torch.Tensor = None   # the model's predicted class of the node


def conv(layer, x, sg: SubGraph, edge_mask):
    if sg.fast is not None:
        return fast_rgcn(layer, x, sg.fast, edge_mask)
    if edge_mask is None:
        return layer(x, sg.edge_index, sg.edge_type)                       # plain PyG RGCNConv
    return rgcn_reference(layer, x, sg.edge_index, sg.edge_type, edge_mask)


def sub_forward(model, sg: SubGraph, edge_mask=None):
    """Eval-mode forward on the subgraph: (logits, output of the last message-passing layer)."""
    x = model.node_emb.weight[sg.subset]
    x = F.relu(conv(model.conv1, x, sg, edge_mask))
    emb = conv(model.conv2, x, sg, edge_mask)
    return model.classifier(F.relu(emb)), emb


@torch.no_grad()
def full_embeddings(model, graph) -> torch.Tensor:
    """Output of the last message-passing layer on the full graph (eval mode)."""
    x = model.node_emb.weight
    x = F.relu(model.conv(model.conv1, x, graph.edge_index, graph.edge_type, None))
    return model.conv(model.conv2, x, graph.edge_index, graph.edge_type, None)


@torch.no_grad()
def build_subgraph(model, graph, node: int, emb_full: torch.Tensor | None = None) -> SubGraph:
    subset, ei, mapping, emask = k_hop_subgraph(node, NUM_HOPS, graph.edge_index, relabel_nodes=True,
                                                num_nodes=graph.num_nodes)
    et = graph.edge_type[emask]
    fast = build_fast_rgcn_index(ei, et, len(subset)) if model.fast_index is not None else None
    sg = SubGraph(subset, ei, et, emask.nonzero().squeeze(1), int(mapping[0]), fast)
    sg.hard = k_hop_subgraph(sg.t, NUM_HOPS, ei, num_nodes=len(subset))[3]
    logits, emb = sub_forward(model, sg)
    sg.target = logits[sg.t].argmax()
    sg.emb = emb if emb_full is None else emb_full[subset]
    return sg


class PGExplainer:
    """PyG 2.7.0 PGExplainer (homogeneous, node level) around the model's edge_mask interface."""

    def __init__(self, epochs: int = EPOCHS, lr: float = LR):
        self.epochs = epochs
        self.mlp = Sequential(Linear(-1, HIDDEN), ReLU(), Linear(HIDDEN, 1))
        self.optimizer = torch.optim.Adam(self.mlp.parameters(), lr=lr)

    def temperature(self, epoch: int) -> float:
        return TEMP[0] * pow(TEMP[1] / TEMP[0], epoch / self.epochs)

    @staticmethod
    def inputs(sg: SubGraph) -> torch.Tensor:
        zs = [sg.emb[sg.edge_index[0]], sg.emb[sg.edge_index[1]]]
        zs.append(sg.emb[sg.t].view(1, -1).repeat(zs[0].size(0), 1))
        return torch.cat(zs, dim=-1)

    def train_step(self, epoch: int, model, sg: SubGraph) -> float:
        self.optimizer.zero_grad()
        logits = self.mlp(self.inputs(sg)).view(-1)
        eps = (1 - 2 * BIAS) * torch.rand_like(logits) + BIAS
        mask = (eps.log() - (1 - eps).log() + logits) / self.temperature(epoch)
        y_hat = sub_forward(model, sg, mask.sigmoid())[0][sg.t]
        m = mask[sg.hard].sigmoid()
        masked = 0.99 * m + 0.005
        ent = -masked * masked.log() - (1 - masked) * (1 - masked).log()
        loss = F.cross_entropy(y_hat, sg.target) + m.sum() * EDGE_SIZE + ent.mean() * EDGE_ENT
        loss.backward()
        self.optimizer.step()
        return float(loss.detach())

    @torch.no_grad()
    def explain(self, sg: SubGraph, double: bool = False) -> torch.Tensor:
        """PyG's explanation: sigmoid of the MLP logit in float32. ``double=True`` evaluates the same sigmoid
        of the same float32 logit in float64 (supplementary: float32 returns exactly 0 below about -103)."""
        logits = self.mlp(self.inputs(sg)).view(-1)
        mask = (logits.double() if double else logits).sigmoid()
        mask[~sg.hard] = 0.0
        return mask


def train_pgexplainer(model, subgraphs: list[SubGraph], seed: int, epochs: int = EPOCHS) -> tuple[PGExplainer, list]:
    """Train the MLP: for every epoch, one step per training node, in the given order."""
    torch.manual_seed(seed)
    explainer = PGExplainer(epochs)
    history = []
    for epoch in range(epochs):
        losses = [explainer.train_step(epoch, model, sg) for sg in subgraphs]
        history.append(float(np.mean(losses)))
    return explainer, history


def edge_scores(graph, index: dict, masks: dict) -> tuple[np.ndarray, np.ndarray]:
    """z_fid (allowed sample edges) and z_rul (also the allowed edges of the sample's processes, maximum
    over the samples that reach the edge), exactly as for GNNExplainer (scripts/gnnexplainer_fidelity.py)."""
    rev = index["reverse_of"]
    z_fid, z_rul = np.full(graph.num_edges, -1.0), np.full(graph.num_edges, -1.0)

    def score(e: int, val: dict) -> float:
        r = int(rev[e])
        return val.get(int(e), 0.0) + (val.get(r, 0.0) if r >= 0 else 0.0)

    for s_global, edges in sorted(index["sample_edges"].items()):
        gids, m = masks[int(s_global)]
        val = dict(zip(gids.tolist(), m.tolist()))
        for e in edges:
            z_fid[e] = score(e, val)
            z_rul[e] = max(z_rul[e], z_fid[e])
            for pe in index["process_edges"].get(int(graph.dst[e]), []):
                z_rul[pe] = max(z_rul[pe], score(pe, val))
    return z_fid, z_rul


def tie_stats(index: dict, z: np.ndarray, sample_nodes) -> dict:
    """How often the keep-top-k choice of a sample is decided by equal scores (ties keep edge order)."""
    out = {"samples": 0, "samples_with_2+_edges": 0, "all_scores_exactly_0": 0,
           **{f"top{k}_boundary_tied": 0 for k in (1, 3, 5)}}
    for s in sample_nodes:
        v = np.sort(z[index["sample_edges"][int(s)]])[::-1]
        out["samples"] += 1
        if len(v) < 2:
            continue
        out["samples_with_2+_edges"] += 1
        out["all_scores_exactly_0"] += int((v == 0).all())
        for k in (1, 3, 5):
            out[f"top{k}_boundary_tied"] += int(len(v) > k and v[k - 1] == v[k])
    return out


def run_job(job: str, cfg: dict, g, splits, index: dict, out: Path, embeddings: str) -> None:
    seed, fold = map(int, job.split("_"))
    path = out / f"res_s{seed}_f{fold}.json"
    if path.exists():
        print("skip", job, flush=True)
        return
    baselines = ROOT / "outputs" / "baselines"
    stored = json.load(open(ROOT / "outputs" / "runs" / "pipeline" / f"D1_s{seed}_f{fold}.json"))
    gx_res = json.load(open(baselines / "gnnexplainer" / f"res_s{seed}_f{fold}.json"))
    gx_z = np.load(baselines / "gnnexplainer" / f"z_s{seed}_f{fold}.npz")["z_fid"]
    split, ms = get_split(splits, fold), model_seed(seed, fold)
    ks = [str(k) for k in cfg["explainer"]["fidelity_k"]]

    t0 = time.time()
    model, base, preds = stage1_train_encoder(g, split, "rgcn", ms, cfg)
    same_preds = preds[split["test"]].tolist() == stored["baseline_test_preds"]
    t1 = time.time()
    st2 = stage2_explain(g, model, split, ms, cfg, index)          # trained heads, random
    t2 = time.time()
    heads = summary(stage3_rules(g, st2["conditions"]["trained"], preds, split, cfg))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    fid = {k: {"trained": st2["fidelity"][k]["trained"], "random": st2["fidelity"][k]["random"],
               "untrained": stored["fidelity"][k]["untrained"],                     # stored value, not recomputed
               "gnnexplainer": fidelity_at_k(model, g, index, gx_z, split["test"], int(k))} for k in ks}
    checks = {"baseline_test_preds_equal_stored": same_preds,
              "trained_fidelity_equals_stored": all(fid[k]["trained"] == stored["fidelity"][k]["trained"] for k in ks),
              "random_fidelity_equals_stored": all(fid[k]["random"] == stored["fidelity"][k]["random"] for k in ks),
              "gnnexplainer_fidelity_equals_stored": all(fid[k]["gnnexplainer"] == gx_res["fidelity"][k]["gnnexplainer"]
                                                         for k in ks),
              "heads_rules_equal_stored": all(
                  heads["quality_k"][s] == stored["rules"]["trained"]["quality_k"][s]
                  and heads["selected"][s] == [list(stored["rules"]["trained"]["pool"][i]["pattern"])
                                               for i in stored["rules"]["trained"]["selected"][s]]
                  for s in heads["selected"])}
    if not all(checks.values()):
        raise SystemExit(f"{job}: a stored value is not reproduced: {checks}")

    # ---- PGExplainer: subgraphs of all samples, training on S_tr, explanation of every sample
    t3 = time.time()
    emb_full = full_embeddings(model, g) if embeddings == "full" else None
    sgs = {int(s): build_subgraph(model, g, int(s), emb_full) for s in sorted(index["sample_edges"])}
    assert all(bool(sg.hard.all()) for sg in sgs.values())           # the 2-hop subgraph is its own hard mask
    full_pred = model(g.edge_index, g.edge_type)[0].argmax(-1)
    assert all(int(sg.target) == int(full_pred[s]) for s, sg in sgs.items())   # target = the model's prediction
    t4 = time.time()
    train_nodes = [int(g.sample_global[i]) for i in split["train"]]
    explainer, history = train_pgexplainer(model, [sgs[s] for s in train_nodes], ms)
    t5 = time.time()
    masks = {s: (sg.gids, explainer.explain(sg)) for s, sg in sgs.items()}
    z_fid, z_rul = edge_scores(g, index, masks)
    t6 = time.time()
    # supplementary: the same masks with the sigmoid evaluated in float64 (no underflow to exactly 0)
    z_fid64, z_rul64 = edge_scores(g, index, {s: (sg.gids, explainer.explain(sg, double=True)) for s, sg in sgs.items()})
    logit_all = torch.cat([explainer.mlp(explainer.inputs(sg)).view(-1).detach() for sg in sgs.values()])

    for k in ks:
        fid[k]["pgexplainer"] = fidelity_at_k(model, g, index, z_fid, split["test"], int(k))
        fid[k]["pgexplainer_float64"] = fidelity_at_k(model, g, index, z_fid64, split["test"], int(k))
    _, conds = explain_all(g, torch.as_tensor(z_rul), index, cfg["explanation"])
    pg = summary(stage3_rules(g, conds, preds, split, cfg))
    _, conds64 = explain_all(g, torch.as_tensor(z_rul64), index, cfg["explanation"])
    pg64 = summary(stage3_rules(g, conds64, preds, split, cfg))
    all_masks = torch.cat([m for _, m in masks.values()])
    test_nodes = [int(g.sample_global[i]) for i in split["test"]]
    ties = {"float32_all": tie_stats(index, z_fid, sgs), "float32_test": tie_stats(index, z_fid, test_nodes),
            "float64_all": tie_stats(index, z_fid64, sgs), "float64_test": tie_stats(index, z_fid64, test_nodes)}
    res = {
        "seed": seed, "fold": fold, "model_seed": ms, "embeddings": embeddings,
        "hyperparameters": {"epochs": EPOCHS, "lr": LR, "hidden": HIDDEN, "edge_size": EDGE_SIZE,
                            "edge_ent": EDGE_ENT, "temp": list(TEMP), "bias": BIAS},
        "baseline": {k: base[k] for k in ("accuracy", "precision", "recall", "fp_rate", "f1", "best_epoch")},
        "checks": checks, "fidelity": fid, "heads": heads, "pgexplainer": pg, "pgexplainer_float64": pg64,
        "ties": ties,
        "allowed_sample_edge_scores": {"n": int((z_fid >= 0).sum()), "exactly_0_float32": int((z_fid == 0).sum()),
                                       "exactly_0_float64": int((z_fid64 == 0).sum())},
        "mlp_logit_stats": {"min": float(logit_all.min()), "median": float(logit_all.median()),
                            "max": float(logit_all.max()), "share_below_-103": float((logit_all < -103).float().mean())},
        "n_train_nodes": len(train_nodes), "n_explained": len(masks), "train_steps": EPOCHS * len(train_nodes),
        "loss_first_last_epoch": [history[0], history[-1]],
        "mask_stats": {"min": float(all_masks.min()), "mean": float(all_masks.mean()), "max": float(all_masks.max())},
        "seconds": {"stage1": round(t1 - t0, 1), "stage2_heads": round(t2 - t1, 1), "pg_subgraphs": round(t4 - t3, 1),
                    "pg_train": round(t5 - t4, 1), "pg_explain": round(t6 - t5, 1), "total": round(time.time() - t0, 1)},
        "threads": torch.get_num_threads(),
    }
    np.savez_compressed(out / f"z_s{seed}_f{fold}.npz", z_fid=z_fid, z_rul=z_rul, z_fid64=z_fid64, z_rul64=z_rul64)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
    print(job, {k: round(fid[k]["pgexplainer"], 4) for k in ks}, "beam test", pg["quality_k"]["beam"]["test"],
          json.dumps(res["seconds"]), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "default.yaml"))
    ap.add_argument("--jobs", nargs="+", required=True, help="seed_fold, e.g. 0_1")
    ap.add_argument("--embeddings", choices=("subgraph", "full"), default="subgraph")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(1)
    cfg = load_config(a.config)
    g = load_graph("D1", str(resolve(cfg["datasets"]["D1"]["path"])))
    index = explanation_index(g, cfg["explanation"])
    default = ROOT / "outputs" / "baselines" / "pgexplainer" / ("" if a.embeddings == "subgraph" else "full_embeddings")
    out = Path(a.out) if a.out else default
    out.mkdir(parents=True, exist_ok=True)
    for job in a.jobs:
        run_job(job, cfg, g, load_splits(cfg)["D1"], index, out, a.embeddings)


if __name__ == "__main__":
    main()
