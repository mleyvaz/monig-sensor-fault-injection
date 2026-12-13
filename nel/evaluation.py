"""Shared evaluation: one regime classifier for every method, bootstrap CIs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def cv_predict_proba(X: np.ndarray, y: np.ndarray, seed: int, n_splits: int = 5,
                     groups: np.ndarray | None = None) -> np.ndarray:
    """Out-of-fold class probabilities from a standardised multinomial LR.
    With ``groups``, folds never split a group (StratifiedGroupKFold)."""
    n_classes = len(np.unique(y))
    proba = np.zeros((len(y), n_classes))
    if groups is None:
        splits = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y)
    else:
        from sklearn.model_selection import StratifiedGroupKFold
        splits = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y, groups)
    for train, test in splits:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        clf.fit(X[train], y[train])
        proba[test] = clf.predict_proba(X[test])
    return proba


def macro_auroc(y: np.ndarray, proba: np.ndarray) -> float:
    return float(roc_auc_score(y, proba, multi_class="ovr", average="macro"))


def accuracy(y: np.ndarray, proba: np.ndarray) -> float:
    return float(accuracy_score(y, proba.argmax(axis=1)))


def pairwise_auroc(y: np.ndarray, proba: np.ndarray, a: int, b: int) -> float:
    """AUROC for separating regime a from regime b (one pair of classes)."""
    mask = (y == a) | (y == b)
    pa = proba[mask, a] / np.clip(proba[mask, a] + proba[mask, b], 1e-12, None)
    return float(roc_auc_score((y[mask] == a).astype(int), pa))


@dataclass
class CI:
    estimate: float
    low: float
    high: float

    def fmt(self, digits: int = 3) -> str:
        return f"{self.estimate:.{digits}f} [{self.low:.{digits}f}, {self.high:.{digits}f}]"


def bootstrap_ci(metric, y: np.ndarray, proba: np.ndarray, n_boot: int, seed: int,
                 alpha: float = 0.05) -> CI:
    rng = np.random.default_rng(seed)
    est = metric(y, proba)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < len(np.unique(y)):
            continue
        vals.append(metric(y[idx], proba[idx]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return CI(est, float(lo), float(hi))


def paired_bootstrap_diff(metric, y: np.ndarray, proba_a: np.ndarray, proba_b: np.ndarray,
                          n_boot: int, seed: int, alpha: float = 0.05) -> tuple[CI, float]:
    """CI of metric(a) - metric(b) on the same resampled instances, and a
    two-sided bootstrap p-value for the null of zero difference."""
    rng = np.random.default_rng(seed)
    est = metric(y, proba_a) - metric(y, proba_b)
    diffs = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < len(np.unique(y)):
            continue
        diffs.append(metric(y[idx], proba_a[idx]) - metric(y[idx], proba_b[idx]))
    diffs = np.asarray(diffs)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return CI(float(est), float(lo), float(hi)), bootstrap_p(diffs)


def bootstrap_p(diffs: np.ndarray) -> float:
    """Two-sided bootstrap p-value for a zero difference, with the Monte Carlo
    correction (1 + count) / (B + 1), so it is never reported as exactly 0."""
    diffs = np.asarray(diffs)
    B = len(diffs)
    lower = (1 + (diffs <= 0).sum()) / (B + 1)
    upper = (1 + (diffs >= 0).sum()) / (B + 1)
    return float(min(1.0, 2 * min(lower, upper)))


def pairwise_auroc_ci(y: np.ndarray, proba: np.ndarray, a: int, b: int, n_boot: int, seed: int,
                      alpha: float = 0.05) -> CI:
    mask = (y == a) | (y == b)
    ys, ps = y[mask], proba[mask]
    return bootstrap_ci(lambda yy, pp: pairwise_auroc(yy, pp, a, b), ys, ps, n_boot, seed, alpha)
