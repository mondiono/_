"""Ontology check of the stable Beam rules with the HermiT OWL reasoner (paper, Sect. 6.5).

For each stable rule, the script
  1. looks up every class and relation of the rules in the ontology (key ``vocabulary`` of the result) and
     stops if one is missing;
  2. builds the rule body in Description Logic (EL): a technique condition as
     EperformedTechnique.T and a process condition r(T) as EexecutedIn.(Er.T), as a named class
     RExBody_<rule> equivalent to that expression; the bodies are placed under a new, otherwise
     unconstrained class RExRuleBody (the ontology has no Malware class), so the check cannot make the
     ontology inconsistent;
  3. classifies the ontology with HermiT and lists unsatisfiable classes;
  4. counts the malware and benign instances of each rule body over all labelled samples (``reasoner``);
  5. counts the samples on which the rule fires in the PyG graph (structural matching, Eq. (6) of the paper) (``graph``);
  6. explains every difference between the two counts from the asserted facts (``class_hierarchy``): the
     samples that satisfy a rule body only through an individual of a strict subclass of a class in the rule,
     by subclass. A rule matches exactly when every condition is met by an individual whose asserted class is
     the class of the condition; it matches with subclasses when subclasses of that class are accepted too.

Usage (from the repository root):
    python scripts/check_rules_owl.py

Requires: owlready2 (bundles HermiT) and a Java runtime.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import owlready2
from owlready2 import Thing, get_ontology, sync_reasoner_hermit, types

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rexgnn.config import load_config  # noqa: E402
from rexgnn.data import load_graph  # noqa: E402
from rexgnn.rules import build_condition_matches, rule_firing_matrix  # noqa: E402

# Stable Beam rules (paper, Table 4): (relation, class) conditions.
RULES = {
    "R1": [("hadChild", "Process"), ("openedRegistryKey", "ExecutionHijackingRegistryKey")],
    "R2": [("performedTechnique", "T1571")],
    "R3": [("performedTechnique", "T1559")],
    "R4": [("createdFile", "PublicUserDataFile"), ("performedAction", "CreateThread")],
    "R5": [("hadChild", "Process"), ("performedTechnique", "T1055.012")],
    "R6": [("performedAction", "OpenEvent"), ("performedTechnique", "T1057")],
    "R7": [("performedTechnique", "T1071.004")],
}


def reasoner_counts(owl_path: str, examples_path: str) -> dict:
    owlready2.JAVA_MEMORY = 6000
    onto = get_ontology(Path(owl_path).resolve().as_uri()).load()

    def entity(name: str):
        e = onto.search_one(iri="*#" + name)
        if e is None:
            raise KeyError(f"{name} is not defined in the ontology")
        return e

    ex = json.load(open(examples_path))
    malware, benign = set(ex["positive_examples"]), set(ex["negative_examples"])

    # every class and relation of the rules, and the two names used to build the bodies, must be defined
    kinds = {"classes": owlready2.ThingClass, "relations": owlready2.ObjectPropertyClass}
    names = {"classes": ["Sample"] + sorted({c for v in RULES.values() for _, c in v}),
             "relations": ["executedIn"] + sorted({r for v in RULES.values() for r, _ in v})}
    vocabulary = {k: {n: isinstance(onto.search_one(iri="*#" + n), kinds[k]) for n in names[k]} for k in names}
    vocabulary["all_exist"] = all(ok for k in names for ok in vocabulary[k].values())
    if not vocabulary["all_exist"]:
        raise SystemExit(f"a class or relation of the rules is not defined in the ontology: {vocabulary}")
    executed_in = entity("executedIn")
    hierarchy = asserted_counts(onto, entity, malware, benign)        # asserted facts, read before reasoning

    with onto:
        target = types.new_class("RExRuleBody", (Thing,))
        bodies = {}
        for rid, conds in RULES.items():
            expr = entity("Sample")
            for rel, cls in conds:
                r, c = entity(rel), entity(cls)
                # techniques are asserted only on samples, all other condition relations only on processes,
                # so each condition is a single existential restriction (EL), Sect. 4.3
                expr = expr & (r.some(c) if rel == 'performedTechnique' else executed_in.some(r.some(c)))
            bodies[rid] = types.new_class("RExBody_" + rid, (Thing,))
            bodies[rid].equivalent_to = [expr]
            bodies[rid].is_a.append(target)           # grouping only, no label semantics

    start = time.time()
    sync_reasoner_hermit(onto, infer_property_values=False, debug=0)   # raises if inconsistent
    unsat = [c.name for c in owlready2.default_world.inconsistent_classes()]
    counts = {}
    for rid, cls in bodies.items():
        inst = {i.name for i in cls.instances()}
        counts[rid] = {"malware": len(inst & malware), "benign": len(inst & benign)}
    return {"seconds": round(time.time() - start, 1), "unsatisfiable": unsat, "counts": counts}, vocabulary, hierarchy


def asserted_counts(onto, entity, malware: set, benign: set) -> dict:
    """Per rule, from the asserted facts only: the labelled samples that match the rule exactly, those that match
    when strict subclasses of the rule's classes are accepted, and the difference by subclass."""
    executed_in, sample = entity("executedIn"), entity("Sample")

    def fillers(s, rel: str) -> list:
        r = entity(rel)
        return list(r[s]) if rel == "performedTechnique" else [v for p in executed_in[s] for v in r[p]]

    out = {}
    for rid, conds in RULES.items():
        below = {(rel, cls): sorted(c.name for c in entity(cls).descendants() if c.name != cls) for rel, cls in conds}
        exact, wide, only = set(), set(), collections.defaultdict(set)
        for s in sample.instances():
            if s.name not in malware and s.name not in benign:
                continue
            hit_exact, hit_wide, reached = True, True, set()
            for rel, cls in conds:
                asserted = {c.name for v in fillers(s, rel) for c in v.is_a if hasattr(c, "name")}
                direct, sub = cls in asserted, asserted & set(below[(rel, cls)])
                hit_exact, hit_wide = hit_exact and direct, hit_wide and (direct or bool(sub))
                if not direct:
                    reached |= sub
            if hit_exact:
                exact.add(s.name)
            if hit_wide:
                wide.add(s.name)
                if not hit_exact:
                    only[", ".join(sorted(reached))].add(s.name)
        count = lambda names: {"malware": len(names & malware), "benign": len(names & benign)}  # noqa: E731
        out[rid] = {"subclasses_in_ontology": {f"{rel}({cls})": below[(rel, cls)] for rel, cls in conds},
                    "exact": count(exact), "with_subclasses": count(wide),
                    "through_subclass_only": {**count(wide - exact), "total": len(wide - exact),
                                              "by_subclass": {k: count(v) for k, v in sorted(only.items())}}}
    return out


def graph_counts(graph_path: str, cfg: dict) -> dict:
    g = load_graph("D1", graph_path)
    conds = sorted({f"{r}({c})" for v in RULES.values() for r, c in v})
    matches = build_condition_matches(g, conds, cfg["explanation"])
    fire = rule_firing_matrix(matches, [{"pattern": tuple(f"{r}({c})" for r, c in v)} for v in RULES.values()])
    y = np.asarray(g.labels)
    return {rid: {"malware": int((fire[:, j] & (y == 1)).sum()), "benign": int((fire[:, j] & (y == 0)).sum())}
            for j, rid in enumerate(RULES)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--owl", default="Maeco_lite/dataset_1000_v1.owl")
    ap.add_argument("--examples", default="Maeco_lite/dataset_1000_v1_examples.json")
    ap.add_argument("--graph", default="data/dataset_1000_v1_kg.pt")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--out", default="outputs/owl_rule_check.json")
    args = ap.parse_args()

    dl, vocabulary, hierarchy = reasoner_counts(args.owl, args.examples)
    gr = graph_counts(args.graph, load_config(args.config))
    agreement = {rid: {"graph_equals_exact": gr[rid] == hierarchy[rid]["exact"],
                       "reasoner_equals_with_subclasses": dl["counts"][rid] == hierarchy[rid]["with_subclasses"],
                       "reasoner_equals_graph": dl["counts"][rid] == gr[rid]} for rid in RULES}
    print("classes and relations of the rules defined in the ontology:", "all" if vocabulary["all_exist"] else vocabulary)
    print(f"HermiT: ontology with the {len(RULES)} rule axioms is consistent ({dl['seconds']} s)")
    print("unsatisfiable classes:", dl["unsatisfiable"] or "none")
    print(f"{'rule':<5}{'reasoner mal/ben':>18}{'graph mal/ben':>16}  match")
    for rid in RULES:
        d, g = dl["counts"][rid], gr[rid]
        print(f"{rid:<5}{d['malware']:>11}/{d['benign']:<6}{g['malware']:>9}/{g['benign']:<6}  {'yes' if d == g else 'no'}")
    for rid in RULES:
        only = hierarchy[rid]["through_subclass_only"]
        if only["total"]:
            print(f"{rid}: {only['total']} samples match only through a subclass: {only['by_subclass']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"reasoner": dl, "graph": gr, "vocabulary": vocabulary, "class_hierarchy": hierarchy,
               "agreement": agreement}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
