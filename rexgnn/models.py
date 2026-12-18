"""One GNN class with four encoders (R-GCN, RGAT, GCN, GraphSAGE) and explainer heads.

Everything except the convolution layer is shared: learnable node-ID embeddings,
two message-passing layers with ReLU + dropout, a linear classifier on Sample nodes,
and the ``node_scorer`` / ``edge_scorer`` heads used for explanations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, RGATConv, RGCNConv, SAGEConv
from torch_geometric.utils import softmax as pyg_softmax

ENCODERS = ("rgcn", "rgat", "gcn", "sage")


# ---------------------------------------------------------------- fast R-GCN (speed only)

@dataclass
class FastRGCNIndex:
    """Precomputed grouping of edges by (relation, destination) pair."""
    order: torch.Tensor      # [E] edge positions sorted by (relation, dst)
    src: torch.Tensor        # [E] source node of each sorted edge
    norm: torch.Tensor       # [E, 1] 1 / |N_i^r| of each sorted edge
    pair_of_edge: torch.Tensor  # [E] (relation, dst) pair id of each sorted edge
    pair_dst: torch.Tensor   # [P] destination node of each pair
    rel_ids: list[int]       # relations present, in pair order
    rel_sizes: list[int]     # number of pairs per relation


def build_fast_rgcn_index(edge_index: torch.Tensor, edge_type: torch.Tensor, num_nodes: int) -> FastRGCNIndex:
    """Group edges by (relation, destination) once, so every R-GCN call is a few matmuls."""
    src = edge_index[0].numpy()
    dst = edge_index[1].numpy()
    rel = edge_type.numpy().astype(np.int64)
    key = rel * num_nodes + dst
    order = np.argsort(key, kind="stable")
    uniq, pair_of_edge, counts = np.unique(key[order], return_inverse=True, return_counts=True)
    pair_rel = uniq // num_nodes
    rel_ids, rel_sizes = [], []
    for r in np.unique(pair_rel):
        rel_ids.append(int(r))
        rel_sizes.append(int((pair_rel == r).sum()))
    return FastRGCNIndex(
        order=torch.as_tensor(order, dtype=torch.long),
        src=torch.as_tensor(src[order], dtype=torch.long),
        norm=torch.as_tensor(1.0 / counts[pair_of_edge], dtype=torch.float32).unsqueeze(1),
        pair_of_edge=torch.as_tensor(pair_of_edge, dtype=torch.long),
        pair_dst=torch.as_tensor(uniq % num_nodes, dtype=torch.long),
        rel_ids=rel_ids,
        rel_sizes=rel_sizes,
    )


def fast_rgcn(conv: RGCNConv, x: torch.Tensor, index: FastRGCNIndex,
              edge_mask: torch.Tensor | None = None) -> torch.Tensor:
    """R-GCN layer; with an edge mask, every message is multiplied by its mask.

    Plain equivalent (see ``rgcn_reference``): for every relation r and node i,
    sum over j in N_i^r of m_e * x_j / |N_i^r|, multiply by W_r, add x_i W_0 + b.
    Here the per-(r, i) means are computed first for all pairs at once and each
    relation's block of means is multiplied by W_r once (mean and matmul commute).
    """
    msg = x[index.src] * index.norm
    if edge_mask is not None:
        msg = msg * edge_mask[index.order].unsqueeze(1)
    pair_mean = torch.zeros(len(index.pair_dst), x.size(1)).index_add(0, index.pair_of_edge, msg)
    blocks = torch.split(pair_mean, index.rel_sizes, dim=0)
    weights = conv.weight.unbind(0)
    pair_out = torch.cat([b @ weights[r] for b, r in zip(blocks, index.rel_ids)], dim=0)
    out = torch.zeros(x.size(0), pair_out.size(1)).index_add(0, index.pair_dst, pair_out)
    return out + x @ conv.root + conv.bias


def rgcn_reference(conv: RGCNConv, x: torch.Tensor, edge_index: torch.Tensor,
                   edge_type: torch.Tensor, edge_mask: torch.Tensor | None = None) -> torch.Tensor:
    """R-GCN layer with the optional edge mask, written as one loop over relations.

    The normaliser |N_i^r| counts all edges (masked or not); the self term is never masked.
    """
    n = x.size(0)
    out = x @ conv.root + conv.bias
    for r in range(conv.weight.size(0)):
        sel = edge_type == r
        if not bool(sel.any()):
            continue
        src, dst = edge_index[0, sel], edge_index[1, sel]
        msg = x[src] @ conv.weight[r]
        if edge_mask is not None:
            msg = msg * edge_mask[sel].unsqueeze(1)
        deg = torch.bincount(dst, minlength=n).clamp(min=1).unsqueeze(1).to(x.dtype)
        out = out + torch.zeros(n, msg.size(1)).index_add(0, dst, msg) / deg
    return out


def fast_rgat(conv: RGATConv, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor,
              index: FastRGCNIndex) -> torch.Tensor:
    """RGAT layer for PyG's default RGATConv (1 head, additive self-attention,
    across-relation softmax, no attention dropout, sum aggregation).

    Plain equivalent (PyG): per edge, o_i = x_i W_r, o_j = x_j W_r,
    a_e = softmax_i(leaky_relu(o_i q + o_j k)), out_i = sum_e a_e o_j + b.
    PyG materialises a 64x64 W_r for every edge (~1.7 GB on D1); here
    o_i q = x_i (W_r q) and o_j k = x_j (W_r k) use one vector per relation, and
    sum_e a_e x_j W_r is grouped by (relation, destination) before multiplying by W_r.
    """
    assert conv.heads == 1 and conv.num_bases is None and conv.num_blocks is None and conv.mod is None
    assert conv.attention_mode == "additive-self-attention" and conv.attention_mechanism == "across-relation"
    src, dst = edge_index[0], edge_index[1]
    w_q = (conv.weight @ conv.q).squeeze(-1)          # [R, in]
    w_k = (conv.weight @ conv.k).squeeze(-1)          # [R, in]
    logit = (x[dst] * w_q[edge_type]).sum(-1) + (x[src] * w_k[edge_type]).sum(-1)
    alpha = pyg_softmax(F.leaky_relu(logit, conv.negative_slope), dst, num_nodes=x.size(0))
    msg = x[index.src] * alpha[index.order].unsqueeze(1)
    pair_sum = torch.zeros(len(index.pair_dst), x.size(1)).index_add(0, index.pair_of_edge, msg)
    blocks = torch.split(pair_sum, index.rel_sizes, dim=0)
    weights = conv.weight.unbind(0)
    pair_out = torch.cat([b @ weights[r] for b, r in zip(blocks, index.rel_ids)], dim=0)
    out = torch.zeros(x.size(0), pair_out.size(1)).index_add(0, index.pair_dst, pair_out)
    return out + conv.bias


# ---------------------------------------------------------------- model

def make_conv(encoder: str, hidden: int, num_relations: int) -> nn.Module:
    """The only part that differs between encoders: R-GCN, GCN, SAGE or RGAT."""
    if encoder == "rgcn":
        return RGCNConv(hidden, hidden, num_relations)
    if encoder == "rgat":
        return RGATConv(hidden, hidden, num_relations)
    if encoder == "gcn":
        return GCNConv(hidden, hidden)
    if encoder == "sage":
        return SAGEConv(hidden, hidden)
    raise ValueError(f"unknown encoder {encoder!r}")


class GNN(nn.Module):
    """Two-layer GNN on learnable node-ID embeddings, with explainer heads."""

    def __init__(self, encoder: str, num_nodes: int, num_relations: int, num_classes: int = 2,
                 hidden: int = 64, dropout: float = 0.5, fast_index: FastRGCNIndex | None = None):
        super().__init__()
        # parameter creation order is fixed, so a seed gives the same init
        self.encoder = encoder
        self.node_emb = nn.Embedding(num_nodes, hidden)
        self.conv1 = make_conv(encoder, hidden, num_relations)
        self.conv2 = make_conv(encoder, hidden, num_relations)
        self.classifier = nn.Linear(hidden, num_classes)
        self.node_scorer = nn.Linear(hidden, 1)
        self.edge_scorer = nn.Linear(hidden * 2, 1)
        self.dropout = dropout
        self.fast_index = fast_index

    def conv(self, layer: nn.Module, x: torch.Tensor, edge_index: torch.Tensor,
             edge_type: torch.Tensor, edge_mask: torch.Tensor | None) -> torch.Tensor:
        if self.encoder == "rgcn":
            if self.fast_index is not None:
                return fast_rgcn(layer, x, self.fast_index, edge_mask)
            if edge_mask is None:
                return layer(x, edge_index, edge_type)          # plain PyG
            return rgcn_reference(layer, x, edge_index, edge_type, edge_mask)
        if edge_mask is not None:
            raise ValueError("edge masks are only used with the R-GCN encoder")
        if self.encoder == "rgat":
            if self.fast_index is not None:
                return fast_rgat(layer, x, edge_index, edge_type, self.fast_index)
            return layer(x, edge_index, edge_type)
        return layer(x, edge_index)                                # GCN / SAGE ignore edge type

    def forward(self, edge_index: torch.Tensor, edge_type: torch.Tensor,
                edge_mask: torch.Tensor | None = None):
        """Return (logits, final embeddings x, node scores, edge scores) for all nodes / edges."""
        x = self.node_emb.weight
        x = F.dropout(F.relu(self.conv(self.conv1, x, edge_index, edge_type, edge_mask)),
                      p=self.dropout, training=self.training)
        x = F.dropout(F.relu(self.conv(self.conv2, x, edge_index, edge_type, edge_mask)),
                      p=self.dropout, training=self.training)
        logits = self.classifier(x)
        node_scores = self.node_scorer(x).squeeze(-1)
        edge_scores = self.edge_scorer(torch.cat([x[edge_index[0]], x[edge_index[1]]], dim=-1)).squeeze(-1)
        return logits, x, node_scores, edge_scores

    def head_parameters(self) -> list[nn.Parameter]:
        return list(self.node_scorer.parameters()) + list(self.edge_scorer.parameters())


def build_model(encoder: str, graph, cfg: dict) -> GNN:
    """Build a fresh model for ``graph``; uses the fast R-GCN / RGAT layers when enabled in the config."""
    fast_index = None
    if (encoder == "rgcn" and cfg["model"]["fast_rgcn"]) or (encoder == "rgat" and cfg["model"]["fast_rgat"]):
        if graph.fast_rgcn_index is None:
            graph.fast_rgcn_index = build_fast_rgcn_index(graph.edge_index, graph.edge_type, graph.num_nodes)
        fast_index = graph.fast_rgcn_index
    return GNN(encoder, graph.num_nodes, graph.num_relations, num_classes=2,
               hidden=cfg["model"]["hidden_dim"], dropout=cfg["model"]["dropout"], fast_index=fast_index)
