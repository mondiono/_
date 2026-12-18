"""Rules from the GNNExplainer ranking (paper, Table 3 and Sect. 6.3): rule selection on the saved edge scores, one
fold-run per call.

GNNExplainer is not run here: the edge scores saved by scripts/gnnexplainer_fidelity.py (z_s{seed}_f{fold}.npz, array
z_rul) are read. An allowed edge of a sample, and every allowed edge of the processes the sample runs, is scored by
the mask of the edge plus the mask of its reverse edge, with the maximum over samples. The baseline is retrained
(Stage 1) because mining needs its predictions on S_tr; its test predictions must equal the stored ones. Rules are
mined and selected by the Stage 3 call of the pipeline (rexgnn.cv.stage3_rules), with the settings of the trained
heads. The script stops if the Top-K or Greedy selection differs from the one stored by gnnexplainer_fidelity.py;
``beam_set_changed`` and ``old_beam_test`` compare the Beam set with the one stored in that file.

Usage: python scripts/gnnexplainer_rules.py 0_1        (seed_fold; skips the job if its result file exists)
Output: outputs/baselines/gnnexplainer_rules/rules_s{seed}_f{fold}.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rexgnn.config import load_config, resolve  # noqa: E402
from rexgnn.cv import get_split, load_splits, model_seed, stage1_train_encoder, stage3_rules  # noqa: E402
from rexgnn.data import load_graph  # noqa: E402
from rexgnn.explain import explain_all, explanation_index  # noqa: E402

BASE = ROOT / "outputs" / "baselines"


def summary(st3: dict) -> dict:
    return {"quality_k": st3["quality_k"], "pool_size": st3["pool_size"], "n_mined": st3["n_mined"],
            "selected": {s: [list(st3["pool"][i]["pattern"]) for i in st3["selected"][s]] for s in st3["selected"]}}


def main() -> None:
    seed, fold = map(int, sys.argv[1].split("_"))
    out = BASE / "gnnexplainer_rules" / f"rules_s{seed}_f{fold}.json"
    if out.exists():
        print("skip", sys.argv[1])
        return
    torch.set_num_threads(1)
    t0 = time.time()
    cfg = load_config(ROOT / "config" / "default.yaml")
    g = load_graph("D1", str(resolve(cfg["datasets"]["D1"]["path"])))
    split, ms = get_split(load_splits(cfg)["D1"], fold), model_seed(seed, fold)
    index = explanation_index(g, cfg["explanation"])
    old = json.load(open(BASE / "gnnexplainer" / f"res_s{seed}_f{fold}.json"))
    stored = json.load(open(ROOT / "outputs" / "runs" / "pipeline" / f"D1_s{seed}_f{fold}.json"))
    _, _, preds = stage1_train_encoder(g, split, "rgcn", ms, cfg)
    assert preds[split["test"]].tolist() == stored["baseline_test_preds"]
    z = np.load(BASE / "gnnexplainer" / f"z_s{seed}_f{fold}.npz")["z_rul"]
    _, conds = explain_all(g, torch.as_tensor(z), index, cfg["explanation"])
    gx = summary(stage3_rules(g, conds, preds, split, cfg))
    for st in ("topk", "greedy"):
        assert gx["selected"][st] == old["gnnexplainer"]["selected"][st], st
        assert gx["quality_k"][st] == old["gnnexplainer"]["quality_k"][st], st
    res = {"seed": seed, "fold": fold, "gnnexplainer": gx,
           "beam_set_changed": {tuple(x) for x in gx["selected"]["beam"]} != {tuple(x) for x in old["gnnexplainer"]["selected"]["beam"]},
           "old_beam_test": old["gnnexplainer"]["quality_k"]["beam"]["test"], "seconds": round(time.time() - t0, 1)}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, out)
    print(sys.argv[1], "beam set changed:", res["beam_set_changed"], res["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
