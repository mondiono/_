"""Samples with identical facts ("twins") across the outer folds, for PE Malware (typed graph) and Maeco-Lite.

Read-only: uses the graphs and the stored folds (outputs/splits.json, outputs_pe/splits.json); nothing is fitted.

Definition. The facts of a sample are its forward-reachable subgraph (reverse relations are not followed):
its own edges, and the edges of the nodes it reaches. Two samples are twins if these subgraphs are equal
after renaming their container nodes. Two levels are computed with the same procedure:

    type level        every reached node counts as its node type (what explanations and rules can express);
    individual level  only the sample itself and its hub nodes (sections on PE Malware, processes on
                      Maeco-Lite) are renamed; every other node must be the very same node.

On the typed PE Malware graph every non-section node is the only node of its type, so both levels coincide.
The comparison is a Weisfeiler-Lehman refinement over forward edges with multisets, iterated until the
partition of the samples stops changing (the depth of the deepest chain is covered).

Per outer fold: test samples that have at least one twin in the training or validation part of that fold
(train + validation = all samples outside the test fold), split by the labels of these twins.

Usage: python scripts/pe_twins.py        -> outputs_pe/twins.json
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rexgnn.data import Graph, load_graph  # noqa: E402

OUT = ROOT / "outputs_pe"
DATASETS = {
    "PE": {"display": "PE Malware (typed graph)", "path": "data/dataset_2_1000_typed_kg.pt", "splits": ("outputs_pe", "PE"),
           "containers": ["Sample", "CodeSection", "InitializedDataSection", "UninitializedDataSection"]},
    "D1": {"display": "Maeco-Lite", "path": "data/dataset_1000_v1_kg.pt", "splits": ("outputs", "D1"),
           "containers": ["Sample", "Process"]},
}


def _h(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def fingerprints(graph: Graph, containers: list[str], level: str, max_rounds: int = 30) -> tuple[list[str], int]:
    """Fingerprint of every sample's forward facts; returns (fingerprints by local sample id, rounds used)."""
    names = np.array(graph.node_type_names)
    node_type = names[graph.node_type]
    fwd = np.where(~graph.relation_is_reverse[graph.rel])[0]
    rel = graph.relation_names[graph.rel]
    out: dict[int, list[tuple[str, int]]] = collections.defaultdict(list)
    for e in fwd:
        out[int(graph.src[e])].append((str(rel[e]), int(graph.dst[e])))
    if level == "type":
        lab = [str(t) for t in node_type]
    else:
        keep = set(containers)
        lab = [str(t) if t in keep else f"node{n}" for n, t in enumerate(node_type)]
    samples = [int(s) for s in graph.sample_global]
    n_groups, rounds = -1, 0
    for rounds in range(1, max_rounds + 1):
        lab = [_h(lab[n] + "|" + ",".join(sorted(f"{r}:{lab[v]}" for r, v in out.get(n, ()))))
               for n in range(graph.num_nodes)]
        k = len({lab[s] for s in samples})
        if k == n_groups:
            break
        n_groups = k
    return [lab[s] for s in samples], rounds


def fold_counts(fp: list[str], labels: np.ndarray, splits: list[dict]) -> list[dict]:
    rows = []
    for s in splits:
        rest = s["train"] + s["val"]
        by_fp, by_fp_train = collections.defaultdict(list), collections.defaultdict(list)
        for i in rest:
            by_fp[fp[i]].append(i)
        for i in s["train"]:
            by_fp_train[fp[i]].append(i)
        with_twin, same, opposite, both, in_train, no_twin = [], 0, 0, 0, 0, []
        for i in s["test"]:
            twins = by_fp.get(fp[i], [])
            if not twins:
                no_twin.append(i)
                continue
            with_twin.append(i)
            in_train += bool(by_fp_train.get(fp[i]))
            eq = sum(int(labels[j] == labels[i]) for j in twins)
            same += eq == len(twins)
            opposite += eq == 0
            both += 0 < eq < len(twins)
        rows.append({"fold": s["fold"], "test": len(s["test"]), "with_twin": len(with_twin),
                     "twins_all_same_label": same, "twins_all_opposite_label": opposite, "twins_both_labels": both,
                     "with_twin_in_train": in_train, "test_without_twin": no_twin, "test_with_twin": with_twin})
    return rows


def analyse() -> dict:
    result = {}
    for key, d in DATASETS.items():
        g = load_graph(key, str(ROOT / d["path"]))
        folder, name = d["splits"]
        splits = json.load(open(ROOT / folder / "splits.json"))[name]
        entry = {"display": d["display"], "samples": g.n_samples, "levels": {}}
        for level in ("type", "individual"):
            fp, rounds = fingerprints(g, d["containers"], level)
            groups = collections.Counter(fp)
            in_group = sum(v for v in groups.values() if v > 1)
            entry["levels"][level] = {"rounds": rounds, "distinct_fact_sets": len(groups),
                                      "samples_with_any_twin": in_group, "folds": fold_counts(fp, g.labels, splits),
                                      "fingerprint": fp}
        result[key] = entry
    return result


def table(folds: list[dict]) -> list[str]:
    md = ["| Fold | Test samples | With a twin in train or validation | Twins all same label | Twins all opposite label | Twins of both labels | With a twin in train |",
          "|---|---|---|---|---|---|---|"]
    for r in folds:
        md.append(f"| {r['fold']} | {r['test']} | {r['with_twin']} ({r['with_twin'] / r['test']:.1%}) | {r['twins_all_same_label']} | "
                  f"{r['twins_all_opposite_label']} | {r['twins_both_labels']} | {r['with_twin_in_train']} |")
    t = {k: sum(r[k] for r in folds) for k in ("test", "with_twin", "twins_all_same_label", "twins_all_opposite_label",
                                               "twins_both_labels", "with_twin_in_train")}
    md.append(f"| all | {t['test']} | {t['with_twin']} ({t['with_twin'] / t['test']:.1%}) | {t['twins_all_same_label']} | "
              f"{t['twins_all_opposite_label']} | {t['twins_both_labels']} | {t['with_twin_in_train']} |")
    return md


def main() -> None:
    res = analyse()
    slim = {k: {**v, "levels": {lv: {kk: vv for kk, vv in d.items() if kk != "fingerprint"} for lv, d in v["levels"].items()}}
            for k, v in res.items()}
    same = res["PE"]["levels"]["type"]["fingerprint"], res["PE"]["levels"]["individual"]["fingerprint"]
    part = lambda fp: sorted(sorted(i for i, f in enumerate(fp) if f == x) for x in set(fp))  # noqa: E731
    slim["PE"]["type_and_individual_level_give_same_partition"] = part(same[0]) == part(same[1])
    OUT.mkdir(exist_ok=True)
    json.dump(slim, open(OUT / "twins.json", "w"), indent=1)
    for k, v in slim.items():
        for lv, d in v["levels"].items():
            print(k, lv, "rounds", d["rounds"], "distinct", d["distinct_fact_sets"], "with any twin", d["samples_with_any_twin"])
            print("\n".join(table(d["folds"])))
    print("PE levels coincide:", slim["PE"]["type_and_individual_level_give_same_partition"])


if __name__ == "__main__":
    main()
