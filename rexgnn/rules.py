"""Rule mining, pruning, candidate pool, structural firing, rule-set selection and RSR.

A condition is the string ``rel(T)``: a relation and a destination node *type*.
A rule is a set of 1-3 conditions with a predicted label. Rules are dicts:

    {"pattern": ("performedTechnique(T1571)", ...),   # sorted condition strings
     "label": 1, "support": int, "n_malware": int, "confidence": float,
     "fidelity": float, "sparsity": float, "score": float, "coverage": float, "length": int}

Only inner-train labels enter ``mine_rules`` and the selection objective.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch

from .data import Graph, edge_dst_type_names, edge_is_reverse, hub_type_names


def parse_condition(cond: str) -> tuple[str, str]:
    """'performedTechnique(T1571)' -> ('performedTechnique', 'T1571')."""
    rel, rest = cond.split("(", 1)
    return rel, rest[:-1]


# ---------------------------------------------------------------- mining (Stage 3a)

def count_patterns(cond_sets: list[set[str]], labels: np.ndarray, preds: np.ndarray,
                   train_idx: np.ndarray, max_size: int) -> dict[tuple, list[int]]:
    """For every pattern of 1..max_size conditions: [support, #malware, #predicted malware] over S_tr."""
    counts: dict[tuple, list[int]] = {}
    for s in sorted(int(i) for i in train_idx):
        conds = sorted(cond_sets[s])
        for k in range(1, min(max_size, len(conds)) + 1):
            for pattern in combinations(conds, k):
                c = counts.setdefault(pattern, [0, 0, 0])
                c[0] += 1
                c[1] += int(labels[s] == 1)
                c[2] += int(preds[s] == 1)
    return counts


def mine_rules(cond_sets: list[set[str]], labels: np.ndarray, preds: np.ndarray,
               train_idx: np.ndarray, cfg_rules: dict) -> list[dict]:
    """Mine all rules from inner-train explanations.

    Support, majority label (ties -> malware) and confidence,
    fidelity to the baseline prediction, sparsity and score,
    explanation coverage. Rules are returned in lexicographic pattern order,
    so every later stable sort breaks ties the same way regardless of index order.
    """
    max_size = cfg_rules["max_size"]
    w = cfg_rules["score_weights"]
    n_train = len(train_idx)
    rules = []
    for pattern, (support, n_mal, n_pred_mal) in sorted(count_patterns(cond_sets, labels, preds, train_idx, max_size).items()):
        n_ben = support - n_mal
        label = 1 if n_mal >= n_ben else 0
        confidence = (n_mal if label == 1 else n_ben) / support
        fidelity = (n_pred_mal if label == 1 else support - n_pred_mal) / support
        sparsity = 1.0 - len(pattern) / max_size
        score = w["confidence"] * confidence + w["fidelity"] * fidelity + w["sparsity"] * sparsity
        rules.append({
            "pattern": pattern, "label": label, "support": support, "n_malware": n_mal,
            "confidence": confidence, "fidelity": fidelity, "sparsity": sparsity, "score": score,
            "coverage": support / n_train, "length": len(pattern),
        })
    return rules


def prune_minimal_rules(rules: list[dict], cfg_rules: dict) -> tuple[list[dict], list[dict]]:
    """Minimal-rule pruning.

    First drop every rule with a condition on a dropped relation (``executedIn``).
    Then drop a rule if some proper subset rule (among the remaining ones) has the same
    label, confidence >= conf - tol and fidelity >= fid - tol.
    """
    drop = tuple(r + "(" for r in cfg_rules["prune_drop_relations"])
    cleaned = [r for r in rules if not any(c.startswith(drop) for c in r["pattern"])]
    lookup = {r["pattern"]: r for r in cleaned}
    tol_c, tol_f = cfg_rules["prune_tol_confidence"], cfg_rules["prune_tol_fidelity"]
    kept, removed = [], []
    for r in cleaned:
        redundant_with = None
        for k in range(1, len(r["pattern"])):
            for sub in combinations(r["pattern"], k):
                s = lookup.get(sub)
                if s is None or s["label"] != r["label"]:
                    continue
                if s["confidence"] >= r["confidence"] - tol_c and s["fidelity"] >= r["fidelity"] - tol_f:
                    redundant_with = sub
                    break
            if redundant_with is not None:
                break
        if redundant_with is None:
            kept.append(r)
        else:
            removed.append({"pattern": r["pattern"], "kept_subset": redundant_with})
    return kept, removed


def build_candidate_pool(rules: list[dict], cfg_rules: dict) -> list[dict]:
    """Candidate pool: strong malware rules ranked by explanation coverage, top 50."""
    p = cfg_rules["pool"]
    pool = [r for r in rules
            if r["label"] == p["label"] and r["support"] >= p["min_support"]
            and r["confidence"] >= p["min_confidence"] and r["fidelity"] >= p["min_fidelity"]
            and r["length"] <= p["max_len"]]
    # Python's sort is stable: ties keep lexicographic pattern order from mine_rules
    pool.sort(key=lambda r: (r["coverage"], r["support"], r["confidence"], r["fidelity"], r["score"]), reverse=True)
    return pool[: p["size"]]


# ---------------------------------------------------------------- structural matching

@dataclass
class ConditionMatches:
    """Every way each condition can hold for each Sample (graph only, no model, no labels).

    direct: Sample --rel--> v with tau(v) = T          rows (condition, sample, edge)
    path:   Sample --hub--> p --rel--> v, tau(v) = T   rows (condition, sample, edge1, edge2)
    """
    conditions: list[str]
    n_samples: int
    present: np.ndarray        # [C, S] bool: condition holds for sample
    direct: np.ndarray         # [n, 3] int64
    path: np.ndarray           # [n, 4] int64

    def index(self, cond: str) -> int:
        return self.conditions.index(cond)


def build_condition_matches(graph: Graph, conditions: list[str], cfg_expl: dict) -> ConditionMatches:
    """Find all direct and path matches of each condition, the existential tests of rule firing."""
    conditions = sorted(set(conditions))
    rel_name = graph.relation_names[graph.rel]
    dst_type = edge_dst_type_names(graph)
    forward = ~edge_is_reverse(graph)
    sample_t = graph.node_type_names.index(cfg_expl["sample_type"])
    hub_types = hub_type_names(cfg_expl)                 # one hub type on D1, several on PE Malware
    from_sample = graph.node_type[graph.src] == sample_t
    from_hub = np.isin(graph.node_type[graph.src], [graph.node_type_names.index(t) for t in hub_types])
    sample_local = graph.src - graph.node_offset[sample_t]

    # Sample --hub_relation--> hub edges (executedIn -> Process on D1), grouped by the hub node they reach
    hub_edges = np.where(forward & from_sample & (rel_name == cfg_expl["hub_relation"])
                         & np.isin(dst_type, hub_types))[0]
    into_hub: dict[int, list[tuple[int, int]]] = {}
    for e1 in hub_edges:
        into_hub.setdefault(int(graph.dst[e1]), []).append((int(sample_local[e1]), int(e1)))

    present = np.zeros((len(conditions), graph.n_samples), dtype=bool)
    direct, path = [], []
    for c, cond in enumerate(conditions):
        rel, t = parse_condition(cond)
        base = forward & (rel_name == rel) & (dst_type == t)
        for e in np.where(base & from_sample)[0]:
            direct.append((c, int(sample_local[e]), int(e)))
            present[c, sample_local[e]] = True
        for e2 in np.where(base & from_hub)[0]:
            for s, e1 in into_hub.get(int(graph.src[e2]), []):
                path.append((c, s, e1, int(e2)))
                present[c, s] = True
    return ConditionMatches(conditions, graph.n_samples, present,
                            np.array(direct, dtype=np.int64).reshape(-1, 3),
                            np.array(path, dtype=np.int64).reshape(-1, 4))


def rule_condition_index(matches: ConditionMatches, rules: list[dict]) -> list[list[int]]:
    """Condition indices of every rule."""
    return [[matches.index(c) for c in r["pattern"]] for r in rules]


def rule_firing_matrix(matches: ConditionMatches, rules: list[dict]) -> np.ndarray:
    """Hard structural firing f_rho(s): [S, R] bool, all conditions present."""
    fire = np.zeros((matches.n_samples, len(rules)), dtype=bool)
    for j, cond_idx in enumerate(rule_condition_index(matches, rules)):
        fire[:, j] = matches.present[cond_idx].all(axis=0)
    return fire


# ---------------------------------------------------------------- rule-set objective and selection

def covered_samples(fire: np.ndarray, selected: list[int]) -> np.ndarray:
    """Cov(P): samples on which at least one selected rule fires."""
    if len(selected) == 0:
        return np.zeros(fire.shape[0], dtype=bool)
    return fire[:, selected].any(axis=1)


def label_masks(labels: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks of the malware and benign samples inside ``idx`` (M and B on S_tr)."""
    inside = np.zeros(len(labels), dtype=bool)
    inside[idx] = True
    return inside & (labels == 1), inside & (labels == 0)


def objective_J(fire: np.ndarray, selected: list[int], pool: list[dict],
                malware: np.ndarray, benign: np.ndarray, alpha: float, beta: float) -> float:
    """Rule-set objective J(P)."""
    cov = covered_samples(fire, selected)
    length = sum(pool[i]["length"] for i in selected)
    return float((cov & malware).sum() - alpha * (cov & benign).sum() - beta * length)


def select_rules_topk(pool: list[dict], k: int) -> list[int]:
    """Top-K selection: first K rules by (score, confidence, fidelity, coverage, support)."""
    order = sorted(range(len(pool)), key=lambda i: (pool[i]["score"], pool[i]["confidence"],
                                                     pool[i]["fidelity"], pool[i]["coverage"],
                                                     pool[i]["support"]), reverse=True)
    # sorted(..., reverse=True) keeps equal keys in their original (pool) order
    return order[:k]


def select_rules_greedy(pool: list[dict], fire: np.ndarray, labels: np.ndarray, train_idx: np.ndarray,
                        k: int, alpha: float, beta: float) -> tuple[list[int], list[dict]]:
    """Greedy selection: add the rule with the largest Delta J until Delta J <= 0 or |P| = K.

    Ties go to the first rule in pool order (strict >). Returns the selected pool indices
    and a trace with the gain of every step.
    """
    malware, benign = label_masks(labels, train_idx)
    cov_mal = np.zeros(len(labels), dtype=bool)
    cov_ben = np.zeros(len(labels), dtype=bool)
    selected, trace = [], []
    for step in range(1, k + 1):
        best_gain, best_i, best_dm, best_db = -float("inf"), None, 0, 0
        for i in range(len(pool)):
            if i in selected:
                continue
            new_mal = int((fire[:, i] & malware & ~cov_mal).sum())
            new_ben = int((fire[:, i] & benign & ~cov_ben).sum())
            gain = new_mal - alpha * new_ben - beta * pool[i]["length"]
            if gain > best_gain:
                best_gain, best_i, best_dm, best_db = gain, i, new_mal, new_ben
        if best_i is None or best_gain <= 0:
            break
        selected.append(best_i)
        cov_mal |= fire[:, best_i] & malware
        cov_ben |= fire[:, best_i] & benign
        trace.append({"step": step, "pool_index": best_i, "pattern": list(pool[best_i]["pattern"]),
                      "gain": float(best_gain), "new_malware": best_dm, "new_benign": best_db,
                      "J": objective_J(fire, selected, pool, malware, benign, alpha, beta)})
    return selected, trace


def select_rules_beam(pool: list[dict], fire: np.ndarray, labels: np.ndarray, train_idx: np.ndarray,
                      k: int, width: int, alpha: float, beta: float) -> tuple[list[int], list[dict]]:
    """Beam search: keep the ``width`` best distinct rule sets by J at each depth.

    J depends only on the set of rules, so each set enters a depth once: extensions are
    generated beam slot by slot, pool rule by pool rule, and an extension whose set was
    already generated at this depth is skipped (the first one generated is kept). A stable
    sort keeps the generation order among equal J. The best set seen at any depth (strictly
    better than earlier depths) is returned as the list of its rules in the order they were
    added; the search does not stop when J decreases.
    """
    malware, benign = label_masks(labels, train_idx)
    beam: list[tuple[list[int], float]] = [([], 0.0)]
    best, best_score, trace = [], -float("inf"), []
    for depth in range(1, k + 1):
        extensions, seen = [], set()
        for subset, _ in beam:
            for i in range(len(pool)):
                if i in subset:
                    continue
                new = subset + [i]
                key = frozenset(new)
                if key in seen:          # another ordering of a set already generated at this depth
                    continue
                seen.add(key)
                extensions.append((new, objective_J(fire, new, pool, malware, benign, alpha, beta)))
        extensions.sort(key=lambda t: t[1], reverse=True)
        beam = extensions[:width]
        if not beam:
            break
        if beam[0][1] > best_score:
            best, best_score = beam[0]
        trace.append({"depth": depth, "beam": [{"rules": list(s), "J": sc} for s, sc in beam],
                      "best_so_far": list(best), "best_J": best_score})
    return best, trace


def select_rules(strategy: str, pool: list[dict], fire: np.ndarray, labels: np.ndarray,
                 train_idx: np.ndarray, k: int, cfg_rules: dict) -> list[int]:
    """Dispatch to Top-K / Greedy / Beam with the config's alpha, beta and beam width."""
    if strategy == "topk":
        return select_rules_topk(pool, k)
    if strategy == "greedy":
        return select_rules_greedy(pool, fire, labels, train_idx, k, cfg_rules["alpha"], cfg_rules["beta"])[0]
    if strategy == "beam":
        return select_rules_beam(pool, fire, labels, train_idx, k, cfg_rules["beam_width"],
                                 cfg_rules["alpha"], cfg_rules["beta"])[0]
    raise ValueError(strategy)


# ---------------------------------------------------------------- evaluation of rule sets

def rule_set_quality(fire: np.ndarray, selected: list[int], labels: np.ndarray, idx: np.ndarray) -> dict:
    """Precision when firing, malware coverage and benign trigger rate on ``idx``."""
    malware, benign = label_masks(labels, idx)
    cov = covered_samples(fire, selected)
    fired = int((cov & (malware | benign)).sum())
    fired_mal = int((cov & malware).sum())
    return {
        "n_rules": len(selected),
        "fired": fired,
        "precision": fired_mal / fired if fired else None,
        "malware_coverage": fired_mal / max(int(malware.sum()), 1),
        "benign_trigger_rate": int((cov & benign).sum()) / max(int(benign.sum()), 1),
    }


def coverage_curve(strategy: str, pool: list[dict], fire: np.ndarray, labels: np.ndarray,
                   train_idx: np.ndarray, test_idx: np.ndarray, cfg_rules: dict) -> list[dict]:
    """Coverage and benign trigger rate for K = 1..k_curve; selection always on S_tr."""
    rows = []
    for k in range(1, cfg_rules["k_curve"] + 1):
        sel = select_rules(strategy, pool, fire, labels, train_idx, k, cfg_rules)
        rows.append({"k": k, "n_rules": len(sel),
                     "train": rule_set_quality(fire, sel, labels, train_idx),
                     "test": rule_set_quality(fire, sel, labels, test_idx)})
    return rows


def rule_satisfaction(fire: np.ndarray, rule_labels: list[int], preds: np.ndarray, test_idx: np.ndarray) -> dict:
    """Rule satisfaction rate on S_te: per rule, global (mean) and weighted (by fires)."""
    test = np.zeros(len(preds), dtype=bool)
    test[test_idx] = True
    per_rule = []
    for j, label in enumerate(rule_labels):
        fired = fire[:, j] & test
        n_fired = int(fired.sum())
        n_sat = int((fired & (preds == label)).sum())
        per_rule.append({"fired": n_fired, "satisfied": n_sat, "rsr": n_sat / n_fired if n_fired else None})
    valid = [r for r in per_rule if r["fired"] > 0]
    total = sum(r["fired"] for r in valid)
    return {
        "per_rule": per_rule,
        "global_rsr": float(np.mean([r["rsr"] for r in valid])) if valid else None,
        "weighted_rsr": sum(r["satisfied"] for r in valid) / total if total else None,
        "total_fires": total,
    }


# ---------------------------------------------------------------- soft (differentiable) rule activation

def soft_rule_matrix(matches: ConditionMatches, rule_conds: list[list[int]], z: torch.Tensor) -> torch.Tensor:
    """Soft rule activations a_rho(s), vectorised: [S, R].

    Plain equivalent: ``soft_rule_matrix_loop``. Each match contributes sigma(z_e)
    (direct) or sigma(z_e1) * sigma(z_e2) (path); ``scatter_reduce(amax)`` takes the
    max over the matches of each (condition, sample) cell; the product over a rule's
    conditions is the soft AND. Cells without a match stay 0.
    """
    S, C = matches.n_samples, len(matches.conditions)
    act = torch.zeros(C * S, dtype=z.dtype)
    if len(matches.direct):
        d = torch.as_tensor(matches.direct)
        a = torch.sigmoid(z[d[:, 2]])
        act = act.scatter_reduce(0, d[:, 0] * S + d[:, 1], a, reduce="amax", include_self=True)
    if len(matches.path):
        p = torch.as_tensor(matches.path)
        a = torch.sigmoid(z[p[:, 2]]) * torch.sigmoid(z[p[:, 3]])
        act = act.scatter_reduce(0, p[:, 0] * S + p[:, 1], a, reduce="amax", include_self=True)
    act = act.view(C, S)
    if not rule_conds:
        return torch.zeros(S, 0, dtype=z.dtype)
    return torch.stack([act[c].prod(dim=0) for c in rule_conds], dim=1)


def soft_rule_matrix_loop(matches: ConditionMatches, rule_conds: list[list[int]], z: torch.Tensor) -> torch.Tensor:
    """Soft rule activations a_rho(s) written as a per-sample loop (slow; used to check the vectorised one)."""
    per_cell: dict[tuple[int, int], list[torch.Tensor]] = {}
    for c, s, e in matches.direct.tolist():
        per_cell.setdefault((c, s), []).append(torch.sigmoid(z[e]))
    for c, s, e1, e2 in matches.path.tolist():
        per_cell.setdefault((c, s), []).append(torch.sigmoid(z[e1]) * torch.sigmoid(z[e2]))
    rows = []
    for s in range(matches.n_samples):
        row = []
        for conds in rule_conds:
            value = torch.tensor(1.0, dtype=z.dtype)
            for c in conds:
                acts = per_cell.get((c, s))
                value = value * (torch.stack(acts).max() if acts else torch.tensor(0.0, dtype=z.dtype))
            row.append(value)
        rows.append(torch.stack(row))
    return torch.stack(rows)
