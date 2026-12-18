"""Loading the knowledge graph, adding reverse edges, homogeneous conversion and index maps.

Notation: G = (V, E, R); every edge e = (u, r, v) has a
relation r and every node v a type tau(v). Samples S are the nodes of type ``Sample``.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class Graph:
    """Homogeneous view of a heterogeneous KG plus numpy lookups.

    Node ids are global ids: node types are stacked in ``node_type_names`` order.
    Edges are stacked edge type by edge type in ``edge_type_keys`` order, so edge
    type ``t`` occupies positions ``edge_type_start[t] : edge_type_start[t] + edge_type_count[t]``.
    """
    name: str
    num_nodes: int
    num_relations: int
    edge_index: torch.Tensor            # [2, E] long
    edge_type: torch.Tensor             # [E] long, relation id per edge
    node_type: np.ndarray               # [N] node-type id per node
    node_type_names: list[str]
    node_offset: np.ndarray             # [T+1] first global id of each node type
    edge_type_keys: list[tuple[str, str, str]]
    edge_type_start: np.ndarray         # [R]
    edge_type_count: np.ndarray         # [R]
    relation_names: np.ndarray          # [R] relation name per relation id
    relation_is_reverse: np.ndarray     # [R] True for added/original rev_* relations
    src: np.ndarray                     # [E]
    dst: np.ndarray                     # [E]
    rel: np.ndarray                     # [E]
    sample_global: torch.Tensor         # [S] global id of each Sample (local index = position)
    labels: np.ndarray                  # [S] 0 = benign, 1 = malware
    reverse_types_added: list[str] = field(default_factory=list)
    reverse_types_unguarded_would_add: list[str] = field(default_factory=list)
    fast_rgcn_index: object = None      # filled by models.build_fast_rgcn_index

    @property
    def n_samples(self) -> int:
        return len(self.labels)

    @property
    def num_edges(self) -> int:
        return len(self.src)

    def type_name(self, node: int) -> str:
        return self.node_type_names[self.node_type[node]]

    def local_id(self, node: int) -> int:
        """Index of a node inside its own node type."""
        return int(node - self.node_offset[self.node_type[node]])


def load_heterodata(path: str):
    """Load one of the two provided pickled HeteroData files."""
    return torch.load(path, weights_only=False)


def _has_reverse(key: tuple[str, str, str], existing: set, data) -> bool:
    """True if edge type ``key`` already has a reverse edge type in the graph."""
    src, rel, dst = key
    if (dst, "rev_" + rel, src) in existing:
        return True
    # a rev_x type is the reverse of an existing x type
    if rel.startswith("rev_") and (dst, rel[4:], src) in existing:
        return True
    # a relation from a type to itself whose edge set is symmetric is its own reverse
    if src == dst:
        ei = data[key].edge_index
        fwd = set(map(tuple, ei.t().tolist()))
        bwd = set(map(tuple, ei.flip(0).t().tolist()))
        return fwd == bwd
    return False


def add_reverse_edges(data):
    """Add ``rev_<rel>`` edge types for every edge type that lacks a reverse.

    Each edge type gets a reverse type with flipped edge_index unless that reverse type
    already exists, with one guard: an edge type that is itself a reverse (``rev_x`` with
    ``x`` present) or a symmetric self-relation (``self_loop``) is not reversed again. On D1
    the guard changes nothing; on a graph that stores its reverse and self-loop types the
    unguarded rule would add duplicate ``rev_rev_*`` and ``rev_self_loop`` types.

    Returns the new data object, the list of added types and the list of types the
    unguarded rule would have added.
    """
    data = copy.deepcopy(data)
    existing = set(data.edge_types)
    added, unguarded_would_add, new_edges = [], [], []
    for key in data.edge_types:
        src, rel, dst = key
        rev_key = (dst, "rev_" + rel, src)
        if rev_key not in existing:
            unguarded_would_add.append(rev_key[1])
        if _has_reverse(key, existing, data):
            continue
        new_edges.append((rev_key, data[key].edge_index.flip(0)))
        added.append(rev_key[1])
    for key, ei in new_edges:
        data[key].edge_index = ei
    return data, added, unguarded_would_add


def to_graph(name: str, data, added: list[str], unguarded_would_add: list[str]) -> Graph:
    """Stack node types and edge types into one homogeneous graph.

    The stacking order is the same as ``HeteroData.to_homogeneous()`` (node types and
    edge types in declaration order), so relation ids are stable across runs.
    """
    node_names = list(data.node_types)
    counts = [int(data[nt].num_nodes) for nt in node_names]
    offset = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    node_type = np.repeat(np.arange(len(node_names)), counts)

    keys = list(data.edge_types)
    srcs, dsts, rels, starts, sizes = [], [], [], [], []
    position = 0
    for r, (s_t, _, d_t) in enumerate(keys):
        ei = data[keys[r]].edge_index.numpy()
        srcs.append(ei[0] + offset[node_names.index(s_t)])
        dsts.append(ei[1] + offset[node_names.index(d_t)])
        rels.append(np.full(ei.shape[1], r, dtype=np.int64))
        starts.append(position)
        sizes.append(ei.shape[1])
        position += ei.shape[1]
    src = np.concatenate(srcs).astype(np.int64)
    dst = np.concatenate(dsts).astype(np.int64)
    rel = np.concatenate(rels)

    sample_t = node_names.index("Sample")
    sample_global = torch.arange(offset[sample_t], offset[sample_t + 1], dtype=torch.long)
    rel_names = np.array([k[1] for k in keys])
    return Graph(
        name=name,
        num_nodes=int(offset[-1]),
        num_relations=len(keys),
        edge_index=torch.as_tensor(np.stack([src, dst])),
        edge_type=torch.as_tensor(rel),
        node_type=node_type,
        node_type_names=node_names,
        node_offset=offset,
        edge_type_keys=keys,
        edge_type_start=np.array(starts, dtype=np.int64),
        edge_type_count=np.array(sizes, dtype=np.int64),
        relation_names=rel_names,
        relation_is_reverse=np.array([n.startswith("rev_") for n in rel_names]),
        src=src, dst=dst, rel=rel,
        sample_global=sample_global,
        labels=data["Sample"].y.long().numpy().copy(),
        reverse_types_added=added,
        reverse_types_unguarded_would_add=unguarded_would_add,
    )


def load_graph(name: str, path: str) -> Graph:
    """Load a dataset, add reverse edges and build the homogeneous ``Graph``."""
    data, added, unguarded_would_add = add_reverse_edges(load_heterodata(path))
    return to_graph(name, data, added, unguarded_would_add)


def with_labels(graph: Graph, labels: np.ndarray) -> Graph:
    """Shallow copy of ``graph`` with different Sample labels (used by the leakage test)."""
    g = copy.copy(graph)
    g.labels = np.asarray(labels).copy()
    return g


# ---------------------------------------------------------------- index maps

def edge_dst_type_names(graph: Graph) -> np.ndarray:
    """Type name of the destination node of every edge."""
    return np.array(graph.node_type_names)[graph.node_type[graph.dst]]


def edge_is_reverse(graph: Graph) -> np.ndarray:
    """True for every edge whose relation is a reverse relation."""
    return graph.relation_is_reverse[graph.rel]


def hub_type_names(cfg_expl: dict) -> list[str]:
    """Hub node types of the explanation config: ``hub_type`` is one type name or a list of type names."""
    hub = cfg_expl["hub_type"]
    return [hub] if isinstance(hub, str) else list(hub)


def outgoing_edges(graph: Graph, src_type: str | list[str], relations: list[str]) -> dict[int, np.ndarray]:
    """Map each node of ``src_type`` (one type or several) to its outgoing non-reverse edges with an allowed relation.

    Edge positions are listed in increasing order, which is the tie-breaking order
    used by every stable ranking downstream.
    """
    allowed = np.isin(graph.relation_names[graph.rel], relations)
    src_types = [src_type] if isinstance(src_type, str) else list(src_type)
    from_type = np.isin(graph.node_type[graph.src], [graph.node_type_names.index(t) for t in src_types])
    keep = np.where(allowed & from_type & ~edge_is_reverse(graph))[0]
    groups: dict[int, list[int]] = {}
    for e in keep:
        groups.setdefault(int(graph.src[e]), []).append(int(e))
    return {node: np.array(edges, dtype=np.int64) for node, edges in groups.items()}


def reverse_edge_of(graph: Graph) -> np.ndarray:
    """Position of the reverse edge of every edge (-1 if none).

    ``add_reverse_edges`` builds ``rev_r`` by flipping ``r``'s edge_index, so the i-th
    edge of ``r`` and the i-th edge of ``rev_r`` are each other's reverse. Matching by
    position (not by endpoints) keeps duplicate edges paired correctly.
    """
    out = np.full(graph.num_edges, -1, dtype=np.int64)
    key_to_type = {k: t for t, k in enumerate(graph.edge_type_keys)}
    for t, (s, r, d) in enumerate(graph.edge_type_keys):
        if r.startswith("rev_"):
            continue
        rt = key_to_type.get((d, "rev_" + r, s))
        if rt is None or graph.edge_type_count[rt] != graph.edge_type_count[t]:
            continue
        n = graph.edge_type_count[t]
        fwd = np.arange(graph.edge_type_start[t], graph.edge_type_start[t] + n)
        bwd = np.arange(graph.edge_type_start[rt], graph.edge_type_start[rt] + n)
        out[fwd] = bwd
        out[bwd] = fwd
    return out


def dataset_summary(graph: Graph) -> dict:
    """Small dict of dataset statistics for the report."""
    labels = graph.labels
    n_rev = int(graph.relation_is_reverse.sum())
    return {
        "dataset": graph.name,
        "nodes": graph.num_nodes,
        "node_types": len(graph.node_type_names),
        "edges": graph.num_edges,
        "relations": graph.num_relations,
        "reverse_relations": n_rev,
        "reverse_types_added": len(graph.reverse_types_added),
        "reverse_types_unguarded_rule_would_add": len(graph.reverse_types_unguarded_would_add),
        "samples": graph.n_samples,
        "malware": int((labels == 1).sum()),
        "benign": int((labels == 0).sum()),
    }
