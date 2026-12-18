"""Every figure of the study. Functions take already-aggregated numbers and save a 300-dpi PNG."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DPI = 300
STRATEGY_LABEL = {"topk": "Top-K", "greedy": "Greedy", "beam": "Beam"}
METRIC_LABEL = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "fp_rate": "FP rate", "f1": "F1"}


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def shorten(cond: str) -> str:
    """Label shortening (Tech:/Act:), plus rel(T) -> rel:T for the other relations."""
    cond = cond.replace("performedTechnique(", "Tech:").replace("performedAction(", "Act:")
    return cond.replace("(", ":").replace(")", "")


def barh(ax, labels: list[str], values: list[float], title: str, xlabel: str) -> None:
    ax.barh(labels[::-1], values[::-1], color="#4C72B0")
    ax.set_title(title)
    ax.set_xlabel(xlabel)


def plot_top_techniques(counts: list[tuple[str, int]], path: Path, names: dict[str, str], dataset: str) -> Path:
    """Top-10 performedTechnique targets in malware explanations."""
    labels = [f"{t} {names[t]}" if t in names else t for t, _ in counts]
    fig, ax = plt.subplots(figsize=(9, 5))
    barh(ax, labels, [c for _, c in counts],
         f"Top 10 techniques in {dataset} malware explanations (out-of-fold, seed 0)", "Frequency")
    ax.set_ylabel("MITRE ATT&CK technique")
    return save(fig, path)


def plot_unified_explanation(behaviour: list[tuple[str, float]], terms: list[tuple[str, float]],
                             pairs: list[tuple[tuple[str, str], float]], path: Path) -> Path:
    """(A) behaviour frequency, (B) filtered term importance, (C) pairwise interaction importance."""
    fig, axes = plt.subplots(1, 3, figsize=(19, 7))
    barh(axes[0], [shorten(k) for k, _ in behaviour], [v for _, v in behaviour], "A. Malware behaviour frequency", "Count")
    barh(axes[1], [shorten(k) for k, _ in terms], [v for _, v in terms], "B. Filtered decision-term importance",
         "Importance (mean over fold-runs)")
    barh(axes[2], [" + ".join(shorten(c) for c in k) for k, _ in pairs], [v for _, v in pairs],
         "C. Pairwise rule interaction importance", "Interaction importance (mean over fold-runs)")
    return save(fig, path)


def plot_coverage_curve(curve: dict, strategy: str, path: Path) -> Path:
    """Malware coverage and benign trigger rate vs K; test solid, inner-train dashed, +-1 std."""
    ks = curve["k"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for measure, color, marker, name in (("malware_coverage", "#4C72B0", "o", "Malware coverage"),
                                         ("benign_trigger_rate", "#DD8452", "s", "Benign trigger rate")):
        m, s = np.array(curve["test"][measure]["mean"]), np.array(curve["test"][measure]["std"])
        ax.plot(ks, m, "-" + marker, color=color, label=f"{name} (outer test)")
        ax.fill_between(ks, m - s, m + s, color=color, alpha=0.15)
        mt = np.array(curve["train"][measure]["mean"])
        ax.plot(ks, mt, "--", color=color, alpha=0.8, label=f"{name} (inner train)")
    ax.set_xlabel("Number of selected rules (K)")
    ax.set_ylabel("Rate")
    ax.set_title(f"{STRATEGY_LABEL[strategy]} rule selection: coverage curve")
    ax.set_xticks(ks)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=8)
    return save(fig, path)


def plot_all_strategies(curves: dict, measure: str, path: Path, ylabel: str, ylim: float) -> Path:
    """Beam, Greedy and Top-K (reference) on one axis (outer-test, mean +- 1 std)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for strategy, style, name in (("beam", "-s", "Beam"), ("greedy", "-o", "Greedy"), ("topk", "--o", "Top-K (reference)")):
        c = curves[strategy]
        m, s = np.array(c["test"][measure]["mean"]), np.array(c["test"][measure]["std"])
        ax.plot(c["k"], m, style, label=name)
        ax.fill_between(c["k"], m - s, m + s, alpha=0.12)
    ax.set_xlabel("Number of selected rules (K)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs number of rules (outer test)")
    ax.set_ylim(0, ylim)
    ax.set_xticks(curves["topk"]["k"])
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    return save(fig, path)


def plot_rsr_comparison(values: dict, label: str, path: Path) -> Path:
    """Global and weighted RSR on test, baseline vs REx (mean +- std over fold-runs)."""
    models = ["Baseline R-GCN", f"REx-GNN {label}"]
    x, width = np.arange(2), 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    for offset, key, name in ((-width / 2, "global", "Global RSR"), (width / 2, "weighted", "Weighted RSR")):
        means = [values["baseline"][key][0], values["rex"][key][0]]
        stds = [values["baseline"][key][1], values["rex"][key][1]]
        ax.bar(x + offset, means, width, yerr=stds, capsize=4, label=name)
        for i, v in enumerate(means):
            ax.text(x[i] + offset, v + 0.02, f"{v:.3f}", ha="center")
    ax.set_xticks(x, models)
    ax.set_ylabel("Rule satisfaction rate (outer test)")
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Rule satisfaction rate on held-out samples ({label} rules)")
    ax.legend(loc="lower right")
    return save(fig, path)


def plot_fire_histogram(malware: np.ndarray, benign: np.ndarray, label: str, path: Path) -> Path:
    """Rule fires per test sample, malware vs benign."""
    top = int(max(malware.max(initial=0), benign.max(initial=0)))
    bins = np.arange(top + 2) - 0.5
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(malware, bins=bins, alpha=0.5, label="Malware")
    ax.hist(benign, bins=bins, alpha=0.5, label="Benign")
    ax.set_xlabel("Number of rule fires per test sample")
    ax.set_ylabel("Number of samples")
    ax.set_title(f"Rule firing distribution ({label} rules, outer test, seed 0)")
    ax.legend()
    return save(fig, path)


def plot_fire_greedy_vs_beam(fires: dict, path: Path) -> Path:
    """Side-by-side malware and benign panels, Greedy vs Beam."""
    top = int(max(v.max(initial=0) for v in fires.values()))
    x, width = np.arange(top + 1), 0.35
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, cls in zip(axes, ("malware", "benign")):
        g = [int((fires[("greedy", cls)] == i).sum()) for i in x]
        b = [int((fires[("beam", cls)] == i).sum()) for i in x]
        ax.bar(x - width / 2, g, width, label="REx-GNN Greedy rules")
        ax.bar(x + width / 2, b, width, label="REx-GNN Beam rules")
        ax.set_title(cls.capitalize())
        ax.set_xlabel("Number of rule fires per test sample")
        ax.set_xticks(x)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Number of samples")
    fig.suptitle("Rule firing distribution: Greedy vs Beam (outer test, seed 0)")
    return save(fig, path)


def plot_encoder_comparison(summary: dict, dataset: str, path: Path) -> Path:
    """Grouped bars of the five metrics per encoder, mean +- std over fold-runs."""
    encoders = list(summary)
    metrics = list(METRIC_LABEL)
    x, width = np.arange(len(metrics)), 0.8 / len(encoders)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, enc in enumerate(encoders):
        means = [summary[enc][m][0] for m in metrics]
        stds = [summary[enc][m][1] for m in metrics]
        ax.bar(x + (i - (len(encoders) - 1) / 2) * width, means, width, yerr=stds, capsize=3, label=enc.upper())
    ax.set_xticks(x, [METRIC_LABEL[m] for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Value (outer test)")
    ax.set_title(f"Encoder comparison on {dataset} (mean +- std over fold-runs)")
    ax.legend(ncol=len(encoders))
    ax.grid(axis="y", alpha=0.3)
    return save(fig, path)


def plot_fidelity(fid: dict, path: Path, dataset: str) -> Path:
    """Fidelity@k on test for trained heads and a random ranking."""
    ks = sorted(fid, key=int)
    kinds = (("trained", "Trained heads"), ("random", "Random ranking"))
    x, width = np.arange(len(ks)), 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (kind, name) in enumerate(kinds):
        ax.bar(x + (i - 0.5) * width, [fid[k][kind][0] for k in ks], width,
               yerr=[fid[k][kind][1] for k in ks], capsize=4, label=name)
    ax.set_xticks(x, [f"k = {k}" for k in ks])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fidelity@k (prediction unchanged, outer test)")
    ax.set_title(f"Explanation fidelity on {dataset}: keep only the top-k Sample edges")
    ax.legend(loc="upper left")
    return save(fig, path)


def plot_sensitivity(summary, default_lambda: float, path: Path) -> Path:
    """Stage 5: (A) accuracy and F1, (B) FP rate, (C) global RSR vs lambda.

    Each panel has its own zoomed y-axis (a shared 0-1 axis made the small accuracy and FP-rate changes
    invisible). Categorical x axis, mean +- std bands over fold-runs."""
    lams = list(summary["lambda"])
    x = np.arange(len(lams))
    labels = [f"{v:g}" for v in lams]
    panels = [
        ("A. Accuracy and F1", [("accuracy", "#4C72B0", "o"), ("f1", "#55A868", "s")], "Value (outer test)"),
        ("B. False-positive rate", [("fp_rate", "#C44E52", "^")], "FP rate (outer test)"),
        ("C. Rule satisfaction", [("rsr_global", "#8172B2", "o")], "Global RSR (outer test)"),
    ]
    names = {**METRIC_LABEL, "rsr_global": "Global RSR"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (title, series, ylabel) in zip(axes, panels):
        for metric, color, marker in series:
            m, s = summary[f"{metric}_mean"].to_numpy(), summary[f"{metric}_std"].to_numpy()
            ax.plot(x, m, "-" + marker, color=color, label=names[metric])
            ax.fill_between(x, m - s, m + s, color=color, alpha=0.15)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, labels)
        ax.set_xlabel("λ = λ_rule = λ_expl (λ = 0 is the baseline)")
        if default_lambda in lams:
            ax.axvline(lams.index(default_lambda), color="grey", linestyle="--", linewidth=1, label=f"method (λ = {default_lambda:g})")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Sensitivity of REx-GNN (Beam rules) to the rule-loss weight (mean ± std over 15 fold-runs)")
    return save(fig, path)
