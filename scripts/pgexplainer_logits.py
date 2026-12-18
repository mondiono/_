"""PGExplainer edge ranking from its MLP logits (no underflow, no ties from the sigmoid).

PGExplainer itself is unchanged: scripts/pgexplainer_fidelity.py (same code path, PyG defaults, seed, training
nodes and order, subgraph embeddings). Per fold-run the baseline is retrained, the MLP is retrained, and the MLP
logit l_s(e) of every edge e of the 2-hop subgraph of every sample s is saved.

Checks (the job stops if one fails):
  - the retrained baseline gives the stored test predictions;
  - sigmoid(l) in float32 reproduces the stored z_fid / z_rul, and sigmoid(l) in float64 reproduces the stored
    z_fid64 / z_rul64 of outputs/baselines/pgexplainer/z_s{seed}_f{fold}.npz (computed from the saved logits).

Log-domain score of an allowed edge e of sample s (float64):
    score_s(e) = logaddexp(logsigmoid(l_s(e)), logsigmoid(l_s(rev(e))))     if rev(e) is in the subgraph
               = logsigmoid(l_s(e))                                         otherwise
which is log(mask(e) + mask(rev(e))), i.e. the order of the mask sum in exact arithmetic.
z_fid_log: allowed sample edges. z_rul_log: also the allowed edges of the sample's processes, maximum over the
samples that reach the edge (as before). Edges without a score hold -inf.

Then fidelity@k (rexgnn.explain.fidelity_at_k) on S_te and Stage 3 (stage3_rules) on z_rul_log.

Usage: python scripts/pgexplainer_logits.py --jobs 0_1 ...
Output: outputs/baselines/pgexplainer_logits/res_s{seed}_f{fold}.json, z_s{seed}_f{fold}.npz (z_fid_log, z_rul_log,
logits = float32 logits of all subgraph edges, concatenated in the order of subgraph_edges.npz), and once
subgraph_edges.npz (samples = global node ids in sorted order, offsets, gids = global edge ids).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import pgexplainer_fidelity as pg  # noqa: E402
from gnnexplainer_rules import summary  # noqa: E402
from rexgnn.config import load_config, resolve  # noqa: E402
from rexgnn.cv import get_split, load_splits, model_seed, stage1_train_encoder, stage3_rules  # noqa: E402
from rexgnn.data import load_graph  # noqa: E402
from rexgnn.explain import explain_all, explanation_index, fidelity_at_k  # noqa: E402

OUT = ROOT / "outputs" / "baselines" / "pgexplainer_logits"
MAIN = ROOT / "outputs" / "baselines" / "pgexplainer"


def log_scores(graph, index: dict, logits: dict) -> tuple[np.ndarray, np.ndarray]:
    """z_fid_log and z_rul_log from {sample: (global edge ids, float32 logits)}; same loop as pg.edge_scores."""
    rev = index["reverse_of"]
    z_fid, z_rul = np.full(graph.num_edges, -np.inf), np.full(graph.num_edges, -np.inf)

    def score(e: int, val: dict) -> float:
        a, r = val.get(int(e), -np.inf), int(rev[e])
        b = val.get(r, -np.inf) if r >= 0 else -np.inf
        return float(np.logaddexp(a, b))

    for s_global, edges in sorted(index["sample_edges"].items()):
        gids, l = logits[int(s_global)]
        val = dict(zip(gids.tolist(), F.logsigmoid(l.double()).tolist()))
        for e in edges:
            z_fid[e] = score(e, val)
            z_rul[e] = max(z_rul[e], z_fid[e])
            for pe in index["process_edges"].get(int(graph.dst[e]), []):
                z_rul[pe] = max(z_rul[pe], score(pe, val))
    return z_fid, z_rul


def tie_counts(index: dict, z: np.ndarray, sample_nodes) -> dict:
    out = {"samples": 0, "samples_with_2+_edges": 0, "samples_with_any_equal_scores": 0, "equal_score_pairs": 0,
           **{f"top{k}_boundary_tied": 0 for k in (1, 3, 5)}}
    for s in sample_nodes:
        v = np.sort(z[index["sample_edges"][int(s)]])[::-1]
        out["samples"] += 1
        if len(v) < 2:
            continue
        out["samples_with_2+_edges"] += 1
        eq = int((v[1:] == v[:-1]).sum())
        out["samples_with_any_equal_scores"] += int(eq > 0)
        out["equal_score_pairs"] += eq
        for k in (1, 3, 5):
            out[f"top{k}_boundary_tied"] += int(len(v) > k and v[k - 1] == v[k])
    return out


def run_job(job: str, cfg: dict, g, splits, index: dict) -> None:
    seed, fold = map(int, job.split("_"))
    path = OUT / f"res_s{seed}_f{fold}.json"
    if path.exists():
        print("skip", job, flush=True)
        return
    stored = json.load(open(ROOT / "outputs" / "runs" / "pipeline" / f"D1_s{seed}_f{fold}.json"))
    main_res = json.load(open(MAIN / f"res_s{seed}_f{fold}.json"))
    main_z = np.load(MAIN / f"z_s{seed}_f{fold}.npz")
    split, ms = get_split(splits, fold), model_seed(seed, fold)
    ks = [str(k) for k in cfg["explainer"]["fidelity_k"]]

    t0 = time.time()
    model, base, preds = stage1_train_encoder(g, split, "rgcn", ms, cfg)
    if preds[split["test"]].tolist() != stored["baseline_test_preds"]:
        raise SystemExit(f"{job}: baseline test predictions differ from the stored ones")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    t1 = time.time()
    sgs = {int(s): pg.build_subgraph(model, g, int(s)) for s in sorted(index["sample_edges"])}
    explainer, history = pg.train_pgexplainer(model, [sgs[int(g.sample_global[i])] for i in split["train"]], ms)
    t2 = time.time()
    with torch.no_grad():
        logits = {s: (sg.gids, explainer.mlp(explainer.inputs(sg)).view(-1)) for s, sg in sgs.items()}
    assert all(bool(sg.hard.all()) for sg in sgs.values())

    # ---- check: the saved logits reproduce the stored mask scores
    z32 = pg.edge_scores(g, index, {s: (gid, l.sigmoid()) for s, (gid, l) in logits.items()})
    z64 = pg.edge_scores(g, index, {s: (gid, l.double().sigmoid()) for s, (gid, l) in logits.items()})
    checks = {"baseline_test_preds_equal_stored": True}
    for name, new in (("z_fid", z32[0]), ("z_rul", z32[1]), ("z_fid64", z64[0]), ("z_rul64", z64[1])):
        checks[f"{name}_identical"] = bool(np.array_equal(new, main_z[name]))
        checks[f"{name}_max_abs_diff"] = float(np.abs(new - main_z[name]).max())
    if not all(v for k, v in checks.items() if k.endswith("_identical")):
        raise SystemExit(f"{job}: stored PGExplainer scores are not reproduced: {checks}")

    z_fid, z_rul = log_scores(g, index, logits)
    t3 = time.time()
    samples = sorted(sgs)
    shared = OUT / "subgraph_edges.npz"
    gid_cat = np.concatenate([sgs[s].gids.numpy() for s in samples]).astype(np.int32)
    offsets = np.cumsum([0] + [len(sgs[s].gids) for s in samples])
    if not shared.exists():
        tmp = OUT / f"subgraph_edges.tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, samples=np.array(samples), offsets=offsets, gids=gid_cat)
        os.replace(tmp, shared)
    np.savez_compressed(OUT / f"z_s{seed}_f{fold}.npz", z_fid_log=z_fid, z_rul_log=z_rul,
                        logits=np.concatenate([logits[s][1].numpy() for s in samples]))

    test_nodes = [int(g.sample_global[i]) for i in split["test"]]
    fid = {k: {**{c: main_res["fidelity"][k][c] for c in ("trained", "untrained", "random", "gnnexplainer",
                                                         "pgexplainer", "pgexplainer_float64")},
               "pgexplainer_logits": fidelity_at_k(model, g, index, z_fid, split["test"], int(k))} for k in ks}
    _, conds = explain_all(g, torch.as_tensor(z_rul), index, cfg["explanation"])
    rules = summary(stage3_rules(g, conds, preds, split, cfg))
    scored = z_fid[np.isfinite(z_fid)]
    all_logits = torch.cat([l for _, l in logits.values()])
    res = {"seed": seed, "fold": fold, "model_seed": ms, "checks": checks, "fidelity": fid,
           "pgexplainer_logits": rules,
           "ties_test": tie_counts(index, z_fid, test_nodes), "ties_all": tie_counts(index, z_fid, samples),
           "allowed_sample_edge_scores": {"n": int(len(scored)), "min": float(scored.min()), "max": float(scored.max()),
                                          "not_finite": int((~np.isfinite(z_fid[np.concatenate(
                                              [index["sample_edges"][s] for s in samples])])).sum())},
           "logit_stats": {"n": int(all_logits.numel()), "min": float(all_logits.min()), "max": float(all_logits.max())},
           "loss_first_last_epoch": [history[0], history[-1]],
           "loss_equals_main_run": [history[0], history[-1]] == main_res["loss_first_last_epoch"],
           "seconds": {"stage1": round(t1 - t0, 1), "pg_train": round(t2 - t1, 1), "scores": round(t3 - t2, 1),
                       "total": round(time.time() - t0, 1)}}
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
    print(job, {k: round(fid[k]["pgexplainer_logits"], 4) for k in ks}, "beam test", rules["quality_k"]["beam"]["test"],
          "ties", res["ties_test"], json.dumps(res["seconds"]), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", nargs="+", required=True, help="seed_fold, e.g. 0_1")
    a = ap.parse_args()
    torch.set_num_threads(1)
    cfg = load_config(ROOT / "config" / "default.yaml")
    g = load_graph("D1", str(resolve(cfg["datasets"]["D1"]["path"])))
    index = explanation_index(g, cfg["explanation"])
    OUT.mkdir(parents=True, exist_ok=True)
    for job in a.jobs:
        run_job(job, cfg, g, load_splits(cfg)["D1"], index)


if __name__ == "__main__":
    main()
