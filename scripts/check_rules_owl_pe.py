"""Ontology check of the stable PE Malware rules with the HermiT OWL reasoner (as scripts/check_rules_owl.py on D1).

Stable rule = selected by a strategy in at least ``rules.stable_min_runs`` (3) of the 15 fold-runs.
For each stable rule (of Beam, Greedy or Top-K) the script
  1. builds the rule body in Description Logic (EL) as a named class RExBody_<id> equivalent to
         PEFile AND (one conjunct per condition)
     where a sample condition r(C) (has_action, has_file_feature, has_section) is  r some C
     and a section condition r(C) (has_section_flag, has_section_feature) is  has_section some (r some C);
     the bodies are placed under a new, otherwise unconstrained class RExRuleBody (the ontology has no
     malware class), so the check cannot make the ontology inconsistent;
  2. classifies the ontology with HermiT and lists unsatisfiable classes;
  3. counts the malware and benign instances of each rule body over all labelled samples;
  4. counts the samples on which the rule fires in the typed graph (structural matching of the pipeline);
  5. writes both counts side by side, and for every difference the samples concerned.

The stable rules are read from the stored fold-run files in outputs_pe/runs/pipeline (nothing is re-selected).

Usage: python scripts/check_rules_owl_pe.py      -> outputs_pe/owl_rule_check.json, outputs_pe/stable_rules.csv
Requires: owlready2 (bundles HermiT) and a Java runtime.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import owlready2
import pandas as pd
from owlready2 import Thing, get_ontology, sync_reasoner_hermit, types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rexgnn.config import load_config, resolve  # noqa: E402
from rexgnn.data import load_graph  # noqa: E402
from rexgnn.report import load_pipelines, selected_rules_rows, stability_table  # noqa: E402
from rexgnn.rules import build_condition_matches, parse_condition, rule_firing_matrix  # noqa: E402

OWL = ROOT / "PE_malware" / "dataset_2_1000.owl"
EXAMPLES = ROOT / "PE_malware" / "dataset_2_1000_examples.json"


def stable_rules(cfg: dict) -> pd.DataFrame:
    """Stable rules of every strategy with the number of selections per outer fold (3 seeds per fold)."""
    pipes = load_pipelines(cfg["out_dir"])
    sel = pd.DataFrame(selected_rules_rows(pipes, ["trained"]))
    n_runs = len(pipes)
    stab = stability_table(sel, "trained", cfg["rules"]["stable_min_runs"], n_runs)
    stab = stab[stab.stable].copy()
    per_fold = sel.groupby(["strategy", "rule", "fold"]).size().unstack(fill_value=0)
    folds = sorted(sel.fold.unique())
    stab["per_fold"] = ["/".join(str(int(per_fold.loc[(s, r)].get(f, 0))) for f in folds)
                        for s, r in zip(stab.strategy, stab.rule)]
    stab["fold_runs"] = n_runs
    return stab.reset_index(drop=True)


def reasoner_counts(rules: dict[str, list[tuple[str, str]]], sample_rel: list[str], hub_rel: str) -> dict:
    owlready2.JAVA_MEMORY = 6000
    onto = get_ontology(OWL.resolve().as_uri()).load()

    def entity(name: str):
        e = onto.search_one(iri="*#" + name)
        if e is None:
            raise KeyError(f"{name} is not defined in the ontology")
        return e

    ex = json.load(open(EXAMPLES))
    malware = {n[3:] for n in ex["positive"]}
    benign = {n[3:] for n in ex["negative"]}
    hub = entity(hub_rel)
    axioms = {}
    with onto:
        target = types.new_class("RExRuleBody", (Thing,))
        bodies = {}
        for rid, conds in rules.items():
            expr, text = entity("PEFile"), ["PEFile"]
            for rel, cls in conds:
                r, c = entity(rel), entity(cls)
                if rel in sample_rel:
                    expr, t = expr & r.some(c), f"({rel} some {cls})"
                else:
                    expr, t = expr & hub.some(r.some(c)), f"({hub_rel} some ({rel} some {cls}))"
                text.append(t)
            bodies[rid] = types.new_class("RExBody_" + rid, (Thing,))
            bodies[rid].equivalent_to = [expr]
            bodies[rid].is_a.append(target)           # grouping only, no label semantics
            axioms[rid] = " and ".join(text)
    start = time.time()
    sync_reasoner_hermit(onto, infer_property_values=False, debug=0)   # raises if inconsistent
    unsat = [c.name for c in owlready2.default_world.inconsistent_classes()]
    inst = {rid: sorted(i.name for i in cls.instances()) for rid, cls in bodies.items()}
    counts = {rid: {"malware": len(set(v) & malware), "benign": len(set(v) & benign),
                    "unlabelled": len(set(v) - malware - benign)} for rid, v in inst.items()}
    return {"seconds": round(time.time() - start, 1), "unsatisfiable": unsat, "counts": counts,
            "instances": inst, "axioms": axioms}


def main() -> None:
    cfg = load_config(ROOT / "config" / "pe_malware.yaml")
    stab = stable_rules(cfg)
    texts = list(dict.fromkeys(stab.rule))                      # distinct rules, in table order
    ids = {t: f"P{i + 1}" for i, t in enumerate(texts)}
    rules = {ids[t]: [parse_condition(c) for c in t.split(" AND ")] for t in texts}
    stab.insert(0, "id", [ids[t] for t in stab.rule])

    g = load_graph("PE", str(resolve(cfg["datasets"]["PE"]["path"])))
    conds = sorted({c for t in texts for c in t.split(" AND ")})
    matches = build_condition_matches(g, conds, cfg["explanation"])
    fire = rule_firing_matrix(matches, [{"pattern": tuple(t.split(" AND "))} for t in texts])
    y = np.asarray(g.labels)
    names = json.load(open(ROOT / "outputs_pe" / "sample_mapping.json"))
    names = [names[str(i)] for i in range(g.n_samples)]
    graph = {ids[t]: {"malware": int((fire[:, j] & (y == 1)).sum()), "benign": int((fire[:, j] & (y == 0)).sum())}
             for j, t in enumerate(texts)}

    out = {"n_stable_rules": len(texts), "graph": graph}
    if texts:
        dl = reasoner_counts(rules, cfg["explanation"]["sample_relations"], cfg["explanation"]["hub_relation"])
        diffs = {}
        for j, t in enumerate(texts):
            rid = ids[t]
            in_graph = {names[i] for i in np.where(fire[:, j])[0]}
            in_dl = set(dl["instances"][rid])
            if in_graph != in_dl:
                diffs[rid] = {"only_reasoner": sorted(in_dl - in_graph), "only_graph": sorted(in_graph - in_dl)}
        out.update({"reasoner": {k: v for k, v in dl.items() if k != "instances"}, "differences": diffs,
                    "rules": {ids[t]: t for t in texts}})
        stab["graph_malware"] = [graph[i]["malware"] for i in stab.id]
        stab["graph_benign"] = [graph[i]["benign"] for i in stab.id]
        stab["reasoner_malware"] = [dl["counts"][i]["malware"] for i in stab.id]
        stab["reasoner_benign"] = [dl["counts"][i]["benign"] for i in stab.id]
        stab["counts_match"] = [graph[i] == {k: dl["counts"][i][k] for k in ("malware", "benign")} for i in stab.id]
        print(f"HermiT: ontology with the {len(texts)} rule bodies is consistent ({dl['seconds']} s); "
              f"unsatisfiable classes: {dl['unsatisfiable'] or 'none'}")
        print(stab[["id", "strategy", "times_selected", "per_fold", "graph_malware", "graph_benign",
                    "reasoner_malware", "reasoner_benign", "counts_match", "rule"]].to_string(index=False))
        print("differences:", json.dumps(diffs)[:600])
    stab.to_csv(ROOT / "outputs_pe" / "stable_rules.csv", index=False)
    json.dump(out, open(ROOT / "outputs_pe" / "owl_rule_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
