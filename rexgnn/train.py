"""Generic fold trainer for the baseline and for REx-GNN.

Label use: the loss sees inner-train labels only; early stopping sees inner-val labels
only (cross-entropy, never the rule terms); outer-test labels are used once, by
``evaluate`` after training.
"""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .data import Graph
from .models import GNN, build_model
from .rules import ConditionMatches, soft_rule_matrix, soft_rule_matrix_loop


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def setup_determinism(num_threads: int) -> None:
    """Deterministic CPU execution with a fixed thread count."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(num_threads)


def edge_logits_from_scores(node_scores: torch.Tensor, edge_scores: torch.Tensor,
                            edge_index: torch.Tensor) -> torch.Tensor:
    """Edge logit z_e = edge_scorer([x_u||x_v]) + node_scorer(x_v)."""
    return edge_scores + node_scores[edge_index[1]]


# ---------------------------------------------------------------- REx-GNN rule losses

def rule_consistency_loss(p_malware: torch.Tensor, R: torch.Tensor, rule_labels: list[int],
                          train_mask: torch.Tensor) -> torch.Tensor:
    """L_rule: activation-weighted BCE between p_s(1) and each rule's label, over S_tr."""
    losses = []
    for j, label in enumerate(rule_labels):
        act = R[:, j]
        active = train_mask & (act > 0)
        if not bool(active.any()):
            continue
        target = torch.full_like(p_malware[active], float(label))
        bce = F.binary_cross_entropy(p_malware[active], target, reduction="none")
        losses.append((act[active] * bce).sum() / (act[active].sum() + 1e-8))
    return torch.stack(losses).mean() if losses else torch.tensor(0.0)


def explanation_guided_loss(R: torch.Tensor, rule_labels: list[int], labels: torch.Tensor,
                            train_mask: torch.Tensor) -> torch.Tensor:
    """L_expl: push a_rho(s) towards 1 for malware rules on inner-train malware samples."""
    malware_train = train_mask & (labels == 1)
    losses = []
    for j, label in enumerate(rule_labels):
        if label != 1:
            continue
        act = R[:, j]
        active = malware_train & (act > 0)
        if not bool(active.any()):
            continue
        losses.append(F.binary_cross_entropy(act[active], torch.ones_like(act[active]), reduction="mean"))
    return torch.stack(losses).mean() if losses else torch.tensor(0.0)


# ---------------------------------------------------------------- training

def index_mask(idx: np.ndarray, n: int) -> torch.Tensor:
    m = torch.zeros(n, dtype=torch.bool)
    m[torch.as_tensor(np.asarray(idx), dtype=torch.long)] = True
    return m


def training_loss(model: GNN, graph: Graph, labels: torch.Tensor, train_mask: torch.Tensor,
                  rules: dict | None, cfg: dict) -> torch.Tensor:
    """One forward pass in train mode: cross-entropy for the baseline, plus the two rule terms for REx-GNN."""
    logits, _, node_scores, edge_scores = model(graph.edge_index, graph.edge_type)
    logits_s = logits[graph.sample_global]
    loss = F.cross_entropy(logits_s[train_mask], labels[train_mask])
    if rules is None:
        return loss
    # z comes from the current model in the same forward pass (dropout active), so the
    # rule terms train the encoder and the heads together
    z = edge_logits_from_scores(node_scores, edge_scores, graph.edge_index)
    if cfg["rex"]["vectorised_rules"]:
        R = soft_rule_matrix(rules["matches"], rules["conds"], z)
    else:
        R = soft_rule_matrix_loop(rules["matches"], rules["conds"], z)
    p_malware = F.softmax(logits_s, dim=-1)[:, 1]
    l_rule = rule_consistency_loss(p_malware, R, rules["labels"], train_mask)
    l_expl = explanation_guided_loss(R, rules["labels"], labels, train_mask)
    return loss + cfg["rex"]["lambda_rule"] * l_rule + cfg["rex"]["lambda_expl"] * l_expl


@torch.no_grad()
def validation_loss(model: GNN, graph: Graph, labels: torch.Tensor, val_mask: torch.Tensor) -> float:
    """Early-stopping criterion: cross-entropy on S_va only (eval mode)."""
    model.eval()
    logits = model(graph.edge_index, graph.edge_type)[0][graph.sample_global]
    return float(F.cross_entropy(logits[val_mask], labels[val_mask]))


def train_model(graph: Graph, split: dict, encoder: str, seed: int, cfg: dict,
                rules: dict | None = None) -> tuple[GNN, dict]:
    """Train one model on a fold; baseline if ``rules`` is None, else REx-GNN.

    ``rules`` = {"matches": ConditionMatches, "conds": [[cond idx]], "labels": [rule labels]}.
    Early stopping on inner-val CE, patience from the config, best weights restored.
    """
    set_seed(seed)
    model = build_model(encoder, graph, cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["model"]["lr"], weight_decay=cfg["model"]["weight_decay"])
    labels = torch.as_tensor(graph.labels, dtype=torch.long)
    train_mask = index_mask(split["train"], graph.n_samples)
    val_mask = index_mask(split["val"], graph.n_samples)

    best_val, best_state, best_epoch, waited, epoch = float("inf"), None, 0, 0, 0
    start = time.time()
    for epoch in range(1, cfg["model"]["epochs"] + 1):
        model.train()
        opt.zero_grad()
        loss = training_loss(model, graph, labels, train_mask, rules, cfg)
        loss.backward()
        opt.step()
        val = validation_loss(model, graph, labels, val_mask)
        if val < best_val:
            best_val, best_epoch, waited = val, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited >= cfg["model"]["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    info = {"best_epoch": best_epoch, "epochs_run": epoch, "best_val_loss": best_val,
            "train_seconds": round(time.time() - start, 1)}
    return model, info


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def predict(model: GNN, graph: Graph) -> np.ndarray:
    """Predicted class of every Sample (eval mode, no mask), argmax of the class probabilities."""
    model.eval()
    logits = model(graph.edge_index, graph.edge_type)[0][graph.sample_global]
    return logits.argmax(dim=-1).numpy()


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Accuracy, precision, recall, FP rate and F1 with malware = 1."""
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "fp_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "f1": float(f1),
    }


def evaluate(model: GNN, graph: Graph, test_idx: np.ndarray) -> tuple[dict, np.ndarray]:
    """The single use of outer-test labels: metrics on S_te. Also returns all predictions."""
    preds = predict(model, graph)
    return classification_metrics(graph.labels[test_idx], preds[test_idx]), preds
