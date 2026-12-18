"""Paired comparison of two methods over the same fold-runs."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as st


def mean_std(values) -> tuple[float, float]:
    """Mean and population std (ddof=0) over fold-runs, ignoring None."""
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=0))


def corrected_t_test(diffs: np.ndarray, test_train_ratio: float) -> tuple[float, float]:
    """Nadeau-Bengio corrected resampled t-test.

    t = mean(d) / sqrt((1/J + n_te/n_tr) * var(d)), J-1 degrees of freedom, where J is
    the number of fold-runs and n_te/n_tr the outer test/train size ratio (1/4 for 5 folds).
    The extra n_te/n_tr term accounts for training sets that overlap across folds.
    """
    d = np.asarray(diffs, dtype=float)
    J = len(d)
    var = d.var(ddof=1) if J > 1 else 0.0
    if var == 0:
        return (0.0, 1.0) if d.mean() == 0 else (float("inf") * np.sign(d.mean()), 0.0)
    t = d.mean() / math.sqrt((1.0 / J + test_train_ratio) * var)
    p = 2 * st.t.sf(abs(t), df=J - 1)
    return float(t), float(p)


def paired_stats(a, b, test_train_ratio: float = 0.25, tie_tol: float = 1e-12) -> dict:
    """Paired difference b - a over the same fold-runs: mean, SE, corrected t-test, and the
    number of fold-runs where b is higher / equal / lower than a (direction only, not "better").
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = b - a
    n = len(d)
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    t, p = corrected_t_test(d, test_train_ratio)
    return {
        "n": n, "mean_diff": float(d.mean()), "se": se,
        "n_higher": int((d > tie_tol).sum()), "n_equal": int((np.abs(d) <= tie_tol).sum()),
        "n_lower": int((d < -tie_tol).sum()),
        "t_corrected": t, "p_corrected": p,
    }
