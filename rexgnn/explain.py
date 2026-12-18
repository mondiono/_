"""Post-hoc explanation: label-free head training, explanation extraction and fidelity@k.

Label use: none. The explainer matches the frozen baseline's own predictions on S_tr.
Fidelity@k compares masked and unmasked *predictions* on S_te (no labels).
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F

from .data import Graph, edge_dst_type_names, hub_type_names, outgoing_edges, reverse_edge_of
from .models import GNN
from .train import edge_logits_from_scores, predict


# ---------------------------------------------------------------- edge logits and head training

def edge_logits(model: GNN, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Edge logit z_e from the heads on fixed embeddings x."""
    node_scores = model.node_scorer(x).squeeze(-1)
    edge_scores = model.edge_scorer(torch.cat([x[edge_index[0]], x[edge_index[1]]], dim=-1)).squeeze(-1)
    return edge_logits_from_scores(node_scores, edge_scores, edge_index)


@torch.no_grad()
def frozen_embeddings(model: GNN, graph: Graph) -> tuple[torch.Tensor, torch.Tensor]:
    """Unmasked eval-mode forward: final embeddings x and Sample logits."""
    model.eval()
    logits, x, _, _ = model(graph.edge_index, graph.edge_type)
    return x, logits[graph.sample_global]


def binary_entropy(m: torch.Tensor) -> torch.Tensor:
    return -(m * torch.log(m + 1e-8) + (1 - m) * torch.log(1 - m + 1e-8))


def train_explainer_heads(model: GNN, graph: Graph, train_idx: np.ndarray, cfg: dict) -> dict:
    """Train only node_scorer and edge_scorer, without labels.

    Loss = KL(p_s || p^m_s) averaged over S_tr + lambda_size * mean(m) + lambda_ent * mean(H(m)),
    where m = sigmoid(z) masks every message in both layers.
    The baseline's parameters and predictions must not change: both are asserted.
    """
    c = cfg["explainer"]
    model.eval()                                     # no dropout during explainer training
    x0, logits0 = frozen_embeddings(model, graph)
    idx = torch.as_tensor(np.asarray(train_idx), dtype=torch.long)
    target = F.softmax(logits0[idx], dim=-1)
    preds_before = predict(model, graph)
    head_names = {n for n, _ in model.named_parameters() if n.startswith(("node_scorer", "edge_scorer"))}
    frozen_before = {n: p.detach().clone() for n, p in model.named_parameters() if n not in head_names}

    for name, p in model.named_parameters():
        p.requires_grad_(name in head_names)
    opt = torch.optim.Adam(model.head_parameters(), lr=c["lr"])
    history = []
    for epoch in range(c["epochs"]):
        opt.zero_grad()
        m = torch.sigmoid(edge_logits(model, x0, graph.edge_index))
        logits_m = model(graph.edge_index, graph.edge_type, edge_mask=m)[0][graph.sample_global][idx]
        kl = F.kl_div(F.log_softmax(logits_m, dim=-1), target, reduction="batchmean")
        loss = kl + c["lambda_size"] * m.mean() + c["lambda_ent"] * binary_entropy(m).mean()
        loss.backward()
        opt.step()
        if epoch in (0, c["epochs"] - 1):
            history.append({"epoch": epoch + 1, "loss": float(loss.detach()), "kl": float(kl.detach()),
                            "mean_mask": float(m.detach().mean())})
    for p in model.parameters():
        p.requires_grad_(False)

    preds_after = predict(model, graph)
    assert np.array_equal(preds_before, preds_after), "explainer training changed the classifier"
    for name, p in model.named_parameters():
        if name not in head_names:
            assert torch.equal(p, frozen_before[name]), f"non-head parameter {name} changed"
    return {"history": history, "predictions_unchanged": True, "only_heads_changed": True}


def explainer_edge_logits(model: GNN, graph: Graph) -> torch.Tensor:
    """z for every edge from the model's current heads on its frozen eval embeddings."""
    x0, _ = frozen_embeddings(model, graph)
    with torch.no_grad():
        return edge_logits(model, x0, graph.edge_index)


def untrained_head_copy(model: GNN) -> GNN:
    """Copy of the baseline before head training (its heads are still at initialisation)."""
    return copy.deepcopy(model)


# ---------------------------------------------------------------- explanation extraction

def explanation_index(graph: Graph, cfg_expl: dict) -> dict:
    """Allowed outgoing edges of each Sample and each hub node (Process on D1), non-reverse and allow-listed."""
    return {
        "sample_edges": outgoing_edges(graph, cfg_expl["sample_type"], cfg_expl["sample_relations"]),
        "process_edges": outgoing_edges(graph, hub_type_names(cfg_expl), cfg_expl["process_relations"]),
        "dst_type": edge_dst_type_names(graph),
        "reverse_of": reverse_edge_of(graph),
    }


def top_edges(edges: np.ndarray, z: np.ndarray, k: int) -> np.ndarray:
    """The k highest-scoring edges; ties keep edge order (stable sort)."""
    if len(edges) == 0:
        return edges
    order = np.argsort(-z[edges], kind="stable")
    return edges[order[:k]]


def explain_sample(graph: Graph, s: int, z: np.ndarray, index: dict, cfg_expl: dict) -> list[dict]:
    """Explanation of sample s: its top-10 Sample edges, then top-7 edges of each Process reached."""
    s_global = int(graph.sample_global[s])
    steps = []
    hub_types = hub_type_names(cfg_expl)
    sample_top = top_edges(index["sample_edges"].get(s_global, np.zeros(0, np.int64)), z, cfg_expl["top_sample_edges"])
    for e in sample_top:
        steps.append(edge_step(graph, int(e), z, index))
    for e in sample_top:
        if index["dst_type"][e] not in hub_types:
            continue
        proc_edges = index["process_edges"].get(int(graph.dst[e]), np.zeros(0, np.int64))
        for e2 in top_edges(proc_edges, z, cfg_expl["top_process_edges"]):
            steps.append(edge_step(graph, int(e2), z, index))
    return steps


def edge_step(graph: Graph, e: int, z: np.ndarray, index: dict) -> dict:
    return {"edge": e, "src_type": graph.type_name(int(graph.src[e])),
            "relation": str(graph.relation_names[graph.rel[e]]), "dst_type": str(index["dst_type"][e]),
            "dst_local": graph.local_id(int(graph.dst[e])), "score": float(z[e])}


def condition_set(steps: list[dict]) -> set[str]:
    """Condition set C(s) = { r(tau(v)) : kept edge (u, r, v) }."""
    return {f"{st['relation']}({st['dst_type']})" for st in steps}


def explain_all(graph: Graph, z: torch.Tensor, index: dict, cfg_expl: dict) -> tuple[list[list[dict]], list[set[str]]]:
    """Explanations and condition sets of every Sample (index = local sample id)."""
    z_np = z.detach().numpy()
    steps = [explain_sample(graph, s, z_np, index, cfg_expl) for s in range(graph.n_samples)]
    return steps, [condition_set(st) for st in steps]


# ---------------------------------------------------------------- fidelity@k

def keep_topk_mask(graph: Graph, index: dict, z: np.ndarray | None, k: int,
                   rng: np.random.Generator | None = None) -> torch.Tensor:
    """Edge mask for fidelity@k: every Sample keeps its top-k allowed Sample edges
    (and their reverse edges); its other allowed Sample edges get m_e = 0; all else stays 1.
    ``z = None`` ranks each Sample's edges by a random permutation from ``rng``.
    """
    mask = torch.ones(graph.num_edges)
    for s_global in sorted(index["sample_edges"]):
        edges = index["sample_edges"][s_global]
        if len(edges) <= k:
            continue
        order = rng.permutation(len(edges)) if z is None else np.argsort(-z[edges], kind="stable")
        dropped = edges[order[k:]]
        mask[torch.as_tensor(dropped)] = 0.0
        rev = index["reverse_of"][dropped]
        mask[torch.as_tensor(rev[rev >= 0])] = 0.0
    return mask


@torch.no_grad()
def fidelity_at_k(model: GNN, graph: Graph, index: dict, z: np.ndarray | None, eval_idx: np.ndarray,
                  k: int, rng: np.random.Generator | None = None) -> float:
    """Share of samples in eval_idx (= S_te) whose prediction is unchanged under the keep-top-k mask."""
    model.eval()
    full = model(graph.edge_index, graph.edge_type)[0][graph.sample_global].argmax(-1)
    mask = keep_topk_mask(graph, index, z, k, rng)
    masked = model(graph.edge_index, graph.edge_type, edge_mask=mask)[0][graph.sample_global].argmax(-1)
    idx = torch.as_tensor(np.asarray(eval_idx), dtype=torch.long)
    return float((full[idx] == masked[idx]).float().mean())
