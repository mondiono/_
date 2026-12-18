"""Build the typed PE Malware graph from the ontology.

Inputs (read only):
    PE_malware/dataset_2_1000.owl             ontology (classes, individuals, object properties)
    PE_malware/dataset_2_1000_examples.json   labels: "positive" = malware, "negative" = benign
    outputs_pe/sample_mapping.json            sample position in the graph -> ontology individual (sample order)
Outputs:
    data/dataset_2_1000_typed_kg.pt           HeteroData; node type of a sample = Sample, of every other node = its class
    outputs_pe/typed_graph_checks.json        every check below

Graph: forward edges of the five object properties only (reverse relations are added at load time by
rexgnn.data.add_reverse_edges, as on Maeco-Lite). No data property, no node feature, no self-loop type.
The samples are stored in the order of outputs_pe/sample_mapping.json, the order to which the folds in
outputs_pe/splits.json refer.

A section individual with two asserted section classes gets CodeSection (see DUAL_RULE).

The script stops with an error if a class, a label or the one-to-one sample mapping cannot be recovered, and it
does not overwrite an existing graph file.

Usage: python scripts/build_pe_typed_graph.py
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

import torch
from owlready2 import get_ontology
from torch_geometric.data import HeteroData

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OWL = ROOT / "PE_malware" / "dataset_2_1000.owl"
EXAMPLES = ROOT / "PE_malware" / "dataset_2_1000_examples.json"
NEW = ROOT / "data" / "dataset_2_1000_typed_kg.pt"
OUT = ROOT / "outputs_pe"
MAPPING = OUT / "sample_mapping.json"

RELATIONS = ["has_action", "has_section", "has_file_feature", "has_section_flag", "has_section_feature"]  # order of the edge types
ROOTS = {"PEFile": "Sample", "Section": "Section", "Action": "Action", "FileFeature": "FileFeature",
         "SectionFeature": "SectionFeature", "SectionFlag": "SectionFlag"}
SECTION_CLASSES = ["CodeSection", "InitializedDataSection", "UninitializedDataSection"]
DUAL_RULE = "CodeSection"          # class of a section asserted as CodeSection and a second section class


def fail(msg: str):
    raise SystemExit("STOP: " + msg)


def md5(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def wl(nodes, label: dict, out_edges: dict, rounds: int = 4) -> dict:
    """Weisfeiler-Lehman fingerprints over forward relations (as scripts/map_samples_to_owl.py)."""
    lab = dict(label)
    for _ in range(rounds):
        lab = {n: md5(lab[n] + "|" + ",".join(sorted(f"{r}:{lab[v]}" for r, v in out_edges.get(n, ())))) for n in nodes}
    return lab


def root_of(cls) -> str:
    c = cls
    while getattr(c.is_a[0], "name", "Thing") != "Thing":
        if len(c.is_a) != 1:
            fail(f"class {c.name} has several parents")
        c = c.is_a[0]
    return c.name


def main() -> None:
    checks: dict = {}
    onto = get_ontology(OWL.resolve().as_uri()).load()
    inds = list(onto.individuals())

    # ------------------------------------------------------------ ontology facts (confirmed, not assumed)
    obj_props = {p.name: sorted((a.name, b.name) for a, b in p.get_relations()) for p in onto.object_properties()}
    data_props = {p.name: len(list(p.get_relations())) for p in onto.data_properties()}
    if sorted(obj_props) != sorted(RELATIONS):
        fail(f"unexpected object properties {sorted(obj_props)}")
    checks["ontology"] = {"classes": len(list(onto.classes())), "individuals": len(inds),
                          "object_property_facts": {r: len(obj_props[r]) for r in RELATIONS},
                          "data_properties_not_used": data_props,
                          "disjointness_axioms": OWL.read_text().lower().count("disjoint")}

    # class of every individual
    cls_of, group_of, dual = {}, {}, []
    for i in inds:
        names = [c.name for c in i.is_a if hasattr(c, "name")]
        if len(names) != len(i.is_a) or not names:
            fail(f"individual {i.name} has an anonymous or missing class")
        roots = {root_of(c) for c in i.is_a}
        if len(roots) != 1:
            fail(f"individual {i.name} has classes under several roots: {names}")
        if any(list(c.subclasses()) for c in i.is_a):
            fail(f"individual {i.name} has a class that is not a leaf: {names}")
        group = ROOTS[roots.pop()]
        if len(names) == 1:
            cls = names[0]
        elif group == "Section" and DUAL_RULE in names and len(names) == 2:
            cls = DUAL_RULE
            dual.append({"individual": i.name, "asserted": sorted(names), "used": cls})
        else:
            fail(f"class of {i.name} cannot be recovered: {names}")
        cls_of[i.name], group_of[i.name] = cls, group
    by_group = collections.Counter(group_of.values())
    checks["ontology"]["individuals_by_root"] = dict(by_group)
    checks["ontology"]["sample_classes"] = dict(collections.Counter(cls_of[n] for n in cls_of if group_of[n] == "Sample"))
    checks["dual_class_sections"] = dual
    shared_groups = ("Action", "FileFeature", "SectionFeature", "SectionFlag")
    per_class = collections.Counter(cls_of[n] for n in cls_of if group_of[n] in shared_groups)
    checks["ontology"]["shared_classes_with_one_individual"] = all(v == 1 for v in per_class.values())
    if not checks["ontology"]["shared_classes_with_one_individual"]:
        fail("an action / feature / flag class has more than one individual")
    depth = collections.Counter()
    for n in cls_of:
        if group_of[n] == "Action":
            c, d = onto[cls_of[n]], 0
            while getattr(c.is_a[0], "name", "Thing") != "Thing":
                c, d = c.is_a[0], d + 1
            depth[d] += 1
    checks["ontology"]["action_levels_below_Action"] = dict(depth)
    checks["ontology"]["action_categories"] = len(list(onto.Action.subclasses()))
    checks["ontology"]["leaf_classes_without_individual"] = sorted(
        c.name for c in onto.classes() if not list(c.subclasses()) and not list(c.instances()))
    owners = collections.Counter(b for _, b in obj_props["has_section"])
    checks["ontology"]["sections_with_two_samples"] = sum(v > 1 for v in owners.values())

    # ------------------------------------------------------------ labels
    ex = json.load(open(EXAMPLES))
    if sorted(ex) != ["negative", "positive"]:
        fail(f"unexpected keys in the examples file: {sorted(ex)}")
    label = {}
    for key, y in (("positive", 1), ("negative", 0)):
        for name in ex[key]:
            if not name.startswith("ex:") or name[3:] in label:
                fail(f"bad or duplicate example id {name}")
            label[name[3:]] = y
    samples_onto = {n for n in cls_of if group_of[n] == "Sample"}
    if set(label) != samples_onto:
        fail("the labelled ids are not exactly the sample individuals")
    checks["labels"] = {"positive": sum(label.values()), "negative": len(label) - sum(label.values())}

    # ------------------------------------------------------------ sample order
    mapping = json.load(open(MAPPING))
    if sorted(mapping, key=int) != [str(i) for i in range(len(mapping))]:
        fail("the keys of the sample mapping are not the positions 0 .. n-1")
    names = [mapping[str(i)] for i in range(len(mapping))]
    if len(names) != 1000 or len(set(names)) != 1000 or set(names) != samples_onto:
        fail("the sample mapping is not a one-to-one list of the sample individuals")
    checks["mapping"] = {"by": "outputs_pe/sample_mapping.json: position -> individual name", "samples": len(names),
                         "one_to_one": True}

    # ------------------------------------------------------------ nodes
    node_names: dict[str, list[str]] = {"Sample": names}
    for cls in SECTION_CLASSES:
        node_names[cls] = sorted(n for n in cls_of if cls_of[n] == cls)
    for group in shared_groups:
        for n in sorted((n for n in cls_of if group_of[n] == group), key=lambda n: cls_of[n]):
            node_names[cls_of[n]] = [n]
    node_type = {n: ("Sample" if group_of[n] == "Sample" else cls_of[n]) for n in cls_of}
    pos = {n: i for t in node_names for i, n in enumerate(node_names[t])}
    if sum(len(v) for v in node_names.values()) != len(inds):
        fail("node count differs from the number of individuals")

    data = HeteroData()
    for t, members in node_names.items():
        data[t].num_nodes = len(members)
        data[t].node_name = list(members)
    data["Sample"].y = torch.tensor([label[n] for n in names], dtype=torch.long)
    edges: dict[tuple, list] = collections.defaultdict(list)
    for r in RELATIONS:
        for a, b in obj_props[r]:
            edges[(node_type[a], r, node_type[b])].append((pos[a], pos[b]))
    order = {t: i for i, t in enumerate(node_names)}
    for key in sorted(edges, key=lambda k: (RELATIONS.index(k[1]), order[k[0]], order[k[2]])):
        data[key].edge_index = torch.tensor(sorted(edges[key]), dtype=torch.long).t().contiguous()

    # ------------------------------------------------------------ verification against the ontology
    new_rel = collections.Counter()
    for k in data.edge_types:
        new_rel[k[1]] += int(data[k].edge_index.size(1))
    checks["edge_counts"] = {r: {"new": new_rel[r], "ontology": len(obj_props[r])} for r in RELATIONS}
    checks["edge_counts_identical"] = all(v["new"] == v["ontology"] for v in checks["edge_counts"].values())
    checks["section_class_counts"] = {"new": {c: len(node_names[c]) for c in SECTION_CLASSES}}

    # samples with identical facts: Weisfeiler-Lehman fingerprints over the facts, with every node labelled by its
    # group (sections by their class); groups of samples with equal fingerprint and equal label, by group size
    n_lab = {n: (cls_of[n] if group_of[n] == "Section" else group_of[n]) for n in cls_of}
    n_out = collections.defaultdict(list)
    for r in RELATIONS:
        for a, b in obj_props[r]:
            n_out[a].append((r, b))
    fn = wl(list(cls_of), n_lab, n_out)
    groups = collections.Counter((fn[n], label[n]) for n in names)
    checks["mapping"]["structurally_identical_groups"] = dict(sorted(collections.Counter(groups.values()).items()))

    ok = checks["edge_counts_identical"] and sum(new_rel.values()) == sum(len(v) for v in obj_props.values())
    checks["all_checks_pass"] = bool(ok)
    if not ok:
        OUT.mkdir(exist_ok=True)
        json.dump(checks, open(OUT / "typed_graph_checks_FAILED.json", "w"), indent=1)
        fail("a verification against the ontology failed; see outputs_pe/typed_graph_checks_FAILED.json")

    # ------------------------------------------------------------ label encoding
    words = ("malware", "malicious", "benign", "goodware", "label", "positive", "negative", "clean")
    type_names = list(data.node_types)
    checks["label_encoding"] = {
        "node_type_names_with_label_words": [t for t in type_names if any(w in t.lower() for w in words)],
        "relation_names_with_label_words": [r for r in RELATIONS if any(w in r.lower() for w in words)],
        "sample_node_types": ["Sample"],
        "sample_class_not_used": "ExecutableFile / DynamicLinkLibrary are not node types",
        "node_attributes": {t: sorted(k for k in data[t].keys()) for t in ("Sample", "CodeSection")},
        "names_with_label_words": sum(any(w in n.lower() for w in words) for t in node_names for n in node_names[t]),
    }

    checks["graph"] = {"file": str(NEW.relative_to(ROOT)), "nodes": sum(len(v) for v in node_names.values()),
                       "node_types": len(type_names), "forward_edge_types": len(data.edge_types),
                       "forward_edges": int(sum(new_rel.values())),
                       "node_types_by_root": dict(collections.Counter(
                           "Sample" if t == "Sample" else group_of[node_names[t][0]] for t in type_names))}
    if NEW.exists():
        fail(f"{NEW} already exists; it is not overwritten")
    torch.save(data, NEW)
    OUT.mkdir(exist_ok=True)
    json.dump(checks, open(OUT / "typed_graph_checks.json", "w"), indent=1)
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
