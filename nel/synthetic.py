"""Synthetic generator for the evidential regimes.

Each instance is a set of K sources, each contributing N_k typed observations.

    randomness  every source observes a Bernoulli(p) process, p near 0.5,
                observations are crisp (t or f)
    conflict    sources split into two camps that report opposite crisp values
    paradox     observations are gluts (b) with probability rho, else t/f
    ignorance   almost no observations at all
    vagueness   (supplementary) observations are gaps (n) with probability rho

A contamination rate eps replaces each observation type by a uniformly random
one, so no regime is perfectly clean.

Caveat: the generator is defined in terms of the same quantities NEL measures
(typed counts and provenance), so NEL separating these regimes is expected by
construction. This experiment illustrates the geometry; it is not evidence.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .opinion import NELOpinion, SourceEvidence

REGIMES = ("randomness", "conflict", "paradox", "ignorance")
SUPPLEMENTARY = ("vagueness",)
TYPES = ("t", "f", "b", "n")


@dataclass
class SyntheticConfig:
    n_sources: int = 5
    min_obs: int = 10  # per source, non-ignorance regimes (log-uniform)
    max_obs: int = 1000
    ignorance_max_obs: int = 1  # per source
    p_random_low: float = 0.35
    p_random_high: float = 0.65
    conflict_strength_low: float = 0.85
    conflict_strength_high: float = 1.0
    rho_low: float = 0.5
    rho_high: float = 0.9
    eps: float = 0.05
    W: float = 2.0


def _type_probs(regime: str, source_idx: int, cfg: SyntheticConfig, rng: np.random.Generator,
                shared: dict) -> np.ndarray:
    """Probability of each observation type (t, f, b, n) for one source."""
    if regime in ("randomness", "ignorance"):
        p = shared["p"]
        probs = np.array([p, 1 - p, 0.0, 0.0])
    elif regime == "conflict":
        q = shared["q"]
        camp_a = source_idx in shared["camp_a"]
        probs = np.array([q, 1 - q, 0.0, 0.0]) if camp_a else np.array([1 - q, q, 0.0, 0.0])
    elif regime == "paradox":
        rho = shared["rho"]
        probs = np.array([(1 - rho) / 2, (1 - rho) / 2, rho, 0.0])
    elif regime == "vagueness":
        rho = shared["rho"]
        probs = np.array([(1 - rho) / 2, (1 - rho) / 2, 0.0, rho])
    else:
        raise ValueError(regime)
    return (1 - cfg.eps) * probs + cfg.eps / 4


def sample_instance(regime: str, cfg: SyntheticConfig, rng: np.random.Generator,
                    n_obs: int | None = None) -> NELOpinion:
    """Draw one instance. ``n_obs`` fixes the per-source volume (for curves)."""
    K = cfg.n_sources
    shared = {
        "p": rng.uniform(cfg.p_random_low, cfg.p_random_high),
        "q": rng.uniform(cfg.conflict_strength_low, cfg.conflict_strength_high),
        "rho": rng.uniform(cfg.rho_low, cfg.rho_high),
    }
    n_a = int(rng.integers(1, K))  # both camps non-empty
    shared["camp_a"] = set(rng.choice(K, size=n_a, replace=False).tolist())

    sources = []
    for k in range(K):
        if n_obs is not None:
            n_k = n_obs
        elif regime == "ignorance":
            n_k = int(rng.integers(0, cfg.ignorance_max_obs + 1))
        else:
            n_k = int(np.exp(rng.uniform(np.log(cfg.min_obs), np.log(cfg.max_obs))))
        c = rng.multinomial(n_k, _type_probs(regime, k, cfg, rng, shared))
        sources.append(SourceEvidence(*map(float, c), name=f"s{k}"))
    return NELOpinion.from_sources(sources, cfg.W)


def sample_dataset(n_per_regime: int, cfg: SyntheticConfig, seed: int,
                   regimes: tuple[str, ...] = REGIMES) -> tuple[list[NELOpinion], np.ndarray]:
    rng = np.random.default_rng(seed)
    ops, labels = [], []
    for label, regime in enumerate(regimes):
        for _ in range(n_per_regime):
            ops.append(sample_instance(regime, cfg, rng))
            labels.append(label)
    return ops, np.array(labels)
