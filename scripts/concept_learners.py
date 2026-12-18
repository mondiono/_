"""Ontology concept learners on the same outer folds as REx-GNN (paper, Table 2).

CELOE, OCEL and EvoLearner (Ontolearn) learn a class expression for the malware samples of
S_tr + S_va of each outer fold, with 300 s per run, as in the MAECO-Lite paper (5 minutes per fold);
``--runtime`` and ``--out-dir`` give a shorter run in another folder for a check.
OCEL and CELOE are deterministic. EvoLearner is stochastic and stops at the time limit, so its
results differ between runs even with fixed seeds.
The learned expression classifies a test sample as malware when the sample is an instance
of it (Ontolearn's structural reasoner, as used during learning). Requires the sample
mapping from scripts/map_samples_to_owl.py.

Usage:
    python scripts/concept_learners.py --jobs celoe:0:1 ocel:0:1 evo:0:1 ...
Jobs are algorithm:seed:fold; results go to outputs/concept_learners/.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
from ontolearn.knowledge_base import KnowledgeBase
from ontolearn.learners import CELOE, OCEL, EvoLearner
from ontolearn.learning_problem import PosNegLPStandard
from owlapy import owl_expression_to_dl
from owlapy.iri import IRI
from owlapy.owl_individual import OWLNamedIndividual

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rexgnn.config import load_config  # noqa: E402
from rexgnn.cv import load_splits  # noqa: E402

NS = "https://orbis-security.com/maeco/maeco-lite#"
RUNTIME = 300
LEARNERS = {"celoe": CELOE, "ocel": OCEL, "evo": EvoLearner}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--owl", default="Maeco_lite/dataset_1000_v1.owl")
    ap.add_argument("--examples", default="Maeco_lite/dataset_1000_v1_examples.json")
    ap.add_argument("--mapping", default="outputs/graph_to_owl.json")
    ap.add_argument("--runtime", type=int, default=RUNTIME, help="seconds per run")
    ap.add_argument("--out-dir", default=None, help="result folder (default: outputs/concept_learners)")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--jobs", nargs="+", required=True, help="algorithm:seed:fold, e.g. celoe:0:1")
    a = ap.parse_args()
    cfg = load_config(a.config)
    splits = load_splits(cfg)["D1"]
    kb = KnowledgeBase(path=a.owl)
    mapping = json.load(open(a.mapping))
    malware = set(json.load(open(a.examples))["positive_examples"])
    ind = lambda n: OWLNamedIndividual(IRI.create(NS + n))  # noqa: E731
    out_dir = Path(a.out_dir) if a.out_dir else Path(cfg["out_dir"]) / "concept_learners"
    out_dir.mkdir(parents=True, exist_ok=True)
    for job in a.jobs:
        alg, seed, fold = job.split(":")
        seed, fold = int(seed), int(fold)
        s = next(s for s in splits if s["fold"] == fold)
        train = [mapping[str(i)] for i in s["train"] + s["val"]]
        test = [mapping[str(i)] for i in s["test"]]
        lp = PosNegLPStandard(pos={ind(n) for n in train if n in malware},
                              neg={ind(n) for n in train if n not in malware})
        random.seed(seed)
        np.random.seed(seed)
        model = LEARNERS[alg](knowledge_base=kb, max_runtime=a.runtime)
        t = time.time()
        model.fit(lp)
        secs = time.time() - t
        h = model.best_hypotheses(n=1)
        h = list(h)[0] if isinstance(h, (list, tuple)) or hasattr(h, "__next__") else h
        inst = {i.str.split("#")[-1] for i in kb.individuals(h)}
        y = np.array([n in malware for n in test])
        p = np.array([n in inst for n in test])
        tp, fp = int((p & y).sum()), int((p & ~y).sum())
        fn, tn = int((~p & y).sum()), int((~p & ~y).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn)
        res = {"alg": alg, "fold": fold, "seed": seed, "seconds": round(secs, 1),
               "expression": owl_expression_to_dl(h), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
               "accuracy": (tp + tn) / len(test), "precision": prec, "recall": rec,
               "fp_rate": fp / (fp + tn), "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}
        json.dump(res, open(out_dir / f"res_{alg}_s{seed}_f{fold}.json", "w"), indent=1)
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
