"""Map every Sample node of the PyG graph to its individual in the OWL ontology.

The graph file stores no individual names. Both sides are therefore fingerprinted with
4 rounds of Weisfeiler-Lehman refinement over node types and forward relations, and samples
are matched within groups of equal fingerprint and equal label. Samples in a group of size
> 1 are structurally identical and carry the same label, so no class expression can tell
them apart and any assignment within the group is equivalent.

Usage:
    python scripts/map_samples_to_owl.py
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

from owlready2 import get_ontology

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rexgnn.data import load_graph  # noqa: E402


def _h(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def wl_labels(nodes, label: dict, out_edges: dict, rounds: int = 4) -> dict:
    lab = dict(label)
    for _ in range(rounds):
        lab = {n: _h(lab[n] + "|" + ",".join(sorted(f"{r}:{lab[v]}" for r, v in out_edges.get(n, ()))))
               for n in nodes}
    return lab


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--owl", default="Maeco_lite/dataset_1000_v1.owl")
    ap.add_argument("--examples", default="Maeco_lite/dataset_1000_v1_examples.json")
    ap.add_argument("--graph", default="data/dataset_1000_v1_kg.pt")
    ap.add_argument("--out", default="outputs/graph_to_owl.json")
    a = ap.parse_args()

    g = load_graph("D1", a.graph)
    g_out = collections.defaultdict(list)
    for e in range(g.num_edges):
        if not g.relation_is_reverse[g.rel[e]]:
            g_out[int(g.src[e])].append((str(g.relation_names[g.rel[e]]), int(g.dst[e])))
    g_lab = wl_labels(range(g.num_nodes), {n: g.type_name(n) for n in range(g.num_nodes)}, g_out)

    onto = get_ontology(Path(a.owl).resolve().as_uri()).load()
    inds = list(onto.individuals())
    o_type = {i.name: [c.name for c in i.is_a if hasattr(c, "name")][0] for i in inds}
    o_out = collections.defaultdict(list)
    for i in inds:
        for p in i.get_properties():
            if p.__class__.__name__ == "ObjectPropertyClass":
                o_out[i.name].extend((p.name, v.name) for v in p[i])
    o_lab = wl_labels([i.name for i in inds], o_type, o_out)

    ex = json.load(open(a.examples))
    label = {n: 1 for n in ex["positive_examples"]} | {n: 0 for n in ex["negative_examples"]}
    g_groups, o_groups = collections.defaultdict(list), collections.defaultdict(list)
    for i, s in enumerate(g.sample_global.tolist()):
        g_groups[(g_lab[s], int(g.labels[i]))].append(i)
    for n, y in label.items():
        o_groups[(o_lab[n], y)].append(n)
    mapping = {}
    for key, idx in g_groups.items():
        cands = sorted(o_groups.get(key, []))
        if len(cands) < len(idx):
            raise RuntimeError(f"no ontology match for graph samples {idx}")
        mapping.update({str(i): n for i, n in zip(idx, cands)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(mapping, open(a.out, "w"))
    sizes = collections.Counter(len(v) for v in g_groups.values())
    print(f"mapped {len(mapping)} of {g.n_samples} graph samples; group sizes {dict(sorted(sizes.items()))}")


if __name__ == "__main__":
    main()
