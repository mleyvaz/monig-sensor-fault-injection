"""Multi-category generalisation of I_con (used by the per-source evidential head).

For K sources and C categories with counts O[k, c], the chi-square statistic of
homogeneity is Q = sum_{k,c} (O - E)^2 / E with E[k, c] = row_k * col_c / total,
df = (K' - 1)(C' - 1) over sources and categories with positive totals, and
I^2 = max(0, (Q - df) / Q). For C = 2 this is the binomial I^2 of
``nel.opinion.heterogeneity_i2`` (tested).
"""
from __future__ import annotations

import numpy as np


def multinomial_i2(counts: np.ndarray) -> float:
    O = np.asarray(counts, dtype=float)
    O = O[O.sum(1) > 0]
    if O.shape[0] < 2:
        return 0.0
    O = O[:, O.sum(0) > 0]
    if O.shape[1] < 2:
        return 0.0
    E = O.sum(1, keepdims=True) * O.sum(0, keepdims=True) / O.sum()
    q = float(((O - E) ** 2 / E).sum())
    df = (O.shape[0] - 1) * (O.shape[1] - 1)
    return max(0.0, (q - df) / q) if q > 0 else 0.0


def multinomial_i2_batch(counts: np.ndarray) -> np.ndarray:
    """Vectorised over items: counts has shape (items, K, C)."""
    return np.array([multinomial_i2(c) for c in counts])
