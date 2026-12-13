"""Multinomial NEL: typed evidence about K mutually exclusive outcomes.

An observation about the frame {0, ..., K-1} is of one of four types:

    crisp      "it is outcome i"                       counts c_i
    glut       "it is all of the outcomes in A at once" counts per subset A, |A| >= 2
               (conjunctive: contradictory, since the outcomes exclude each other)
    ambiguous  "it is one of the outcomes in A"         counts per subset A, |A| >= 2
               (disjunctive: partial ignorance about which)
    gap        "it is none of the outcomes"             count n

With effective counts (weight times raw count) N = sum of all counts and prior
weight W, every observation and the prior share one total N + W:

    m_i = c_i/(N+W), m_glut(A), m_amb(A), m_gap = n/(N+W), I_vac = W/(N+W)   (sum to 1)
    T_i = m_i + sum of m_glut(A) over the gluts A that contain i
    F_i = mass of the observations that assert some outcome j != i
          (crisp j != i, or a glut containing some j != i), each observation once
    I_glut = sum_A glut(A)/N, I_amb = sum_A amb(A)/N, I_gap = n/N
    I_con  = multinomial I^2 of the sources' crisp counts (nel.multiclass)

For K = 2 with outcome 0 = x and outcome 1 = not-x, the crisp counts are t and f,
the only glut is {0, 1} (told both) and the gap is told neither: the value equals
the binomial NEL value (T = T_0, F = F_0). An ambiguous observation over the whole
binary frame says nothing and has no binomial counterpart (tested with amb = 0).

Without gluts, ambiguity or gaps, (T_0, ..., T_{K-1}, I_vac) is Josang's multinomial
opinion (b_i = r_i/(R+W), u = W/(R+W)). Ambiguity alone is representable in Josang's
hyper-opinions (belief on composite sets); gluts, gaps and I_con are not.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterable, Mapping, Sequence

import numpy as np

from .multiclass import multinomial_i2
from .opinion import DEFAULT_W


def _subsets(d: Mapping, K: int, what: str) -> dict[frozenset, float]:
    out: dict[frozenset, float] = {}
    for A, v in d.items():
        A = frozenset(A)
        if len(A) < 2 or not A <= set(range(K)):
            raise ValueError(f"{what} subsets must have >= 2 outcomes of the frame, got {sorted(A)}")
        if v < 0:
            raise ValueError(f"{what} counts must be non-negative")
        if v > 0:
            out[A] = out.get(A, 0.0) + float(v)
    return out


@dataclass(frozen=True)
class MultiSourceEvidence:
    """Typed observation counts about a K-outcome frame contributed by one source."""

    crisp: tuple[float, ...]
    glut: Mapping[frozenset, float] = field(default_factory=dict)
    amb: Mapping[frozenset, float] = field(default_factory=dict)
    gap: float = 0.0
    weight: float = 1.0
    name: str = ""
    origin: str = ""   # same non-empty origin = same observations, counted once
    group: str = ""    # same non-empty group = dependent sources, pooled before I_con

    def __post_init__(self) -> None:
        K = len(self.crisp)
        if K < 2:
            raise ValueError("the frame needs at least two outcomes")
        if any(c < 0 for c in self.crisp) or self.gap < 0:
            raise ValueError("counts must be non-negative")
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError("weight must lie in [0, 1]")
        object.__setattr__(self, "crisp", tuple(float(c) for c in self.crisp))
        object.__setattr__(self, "glut", _subsets(self.glut, K, "glut"))
        object.__setattr__(self, "amb", _subsets(self.amb, K, "ambiguous"))

    @property
    def K(self) -> int:
        return len(self.crisp)

    def effective(self) -> tuple[np.ndarray, dict, dict, float]:
        w = self.weight
        return (w * np.array(self.crisp), {A: w * v for A, v in self.glut.items()},
                {A: w * v for A, v in self.amb.items()}, w * self.gap)

    @property
    def total(self) -> float:
        c, g, a, n = self.effective()
        return float(c.sum() + sum(g.values()) + sum(a.values()) + n)

    def scaled(self, factor: float) -> "MultiSourceEvidence":
        return replace(self, crisp=tuple(c * factor for c in self.crisp),
                       glut={A: v * factor for A, v in self.glut.items()},
                       amb={A: v * factor for A, v in self.amb.items()}, gap=self.gap * factor)


def _deduplicate(sources: Sequence[MultiSourceEvidence]) -> list[MultiSourceEvidence]:
    best: dict[str, MultiSourceEvidence] = {}
    out: list[MultiSourceEvidence] = []
    for s in sources:
        if not s.origin:
            out.append(s)
        elif s.origin not in best or s.weight > best[s.origin].weight:
            best[s.origin] = s
    return out + list(best.values())


def _pool_groups(sources: Sequence[MultiSourceEvidence]) -> list[np.ndarray]:
    """Effective crisp count vectors of the independent units (groups pooled)."""
    groups: dict[str, np.ndarray] = {}
    out: list[np.ndarray] = []
    for s in sources:
        c = s.effective()[0]
        if s.group:
            groups[s.group] = groups.get(s.group, 0) + c
        else:
            out.append(c)
    return out + list(groups.values())


@dataclass(frozen=True)
class MultiNELOpinion:
    """A multinomial neutrosophic evidential opinion about a K-outcome frame."""

    K: int
    sources: tuple[MultiSourceEvidence, ...] = field(default_factory=tuple)
    W: float = DEFAULT_W

    def __post_init__(self) -> None:
        if self.W <= 0:
            raise ValueError("W must be positive")
        object.__setattr__(self, "sources", tuple(self.sources))
        if any(s.K != self.K for s in self.sources):
            raise ValueError("every source must use the same frame")

    @classmethod
    def from_sources(cls, sources: Iterable[MultiSourceEvidence], K: int | None = None,
                     W: float = DEFAULT_W) -> "MultiNELOpinion":
        sources = tuple(sources)
        if K is None:
            if not sources:
                raise ValueError("K is needed when there are no sources")
            K = sources[0].K
        return cls(K, sources, W)

    @classmethod
    def vacuous(cls, K: int, W: float = DEFAULT_W) -> "MultiNELOpinion":
        return cls(K, (), W)

    # Pooled counts ----------------------------------------------------------------------
    def pooled(self) -> tuple[np.ndarray, dict, dict, float]:
        c = np.zeros(self.K)
        g: dict[frozenset, float] = {}
        a: dict[frozenset, float] = {}
        n = 0.0
        for s in _deduplicate(self.sources):
            cs, gs, as_, ns = s.effective()
            c = c + cs
            for A, v in gs.items():
                g[A] = g.get(A, 0.0) + v
            for A, v in as_.items():
                a[A] = a.get(A, 0.0) + v
            n += ns
        return c, g, a, n

    @property
    def N(self) -> float:
        c, g, a, n = self.pooled()
        return float(c.sum() + sum(g.values()) + sum(a.values()) + n)

    # Components -------------------------------------------------------------------------
    def masses(self) -> dict:
        """Crisp masses m_i, glut and ambiguity masses per subset, gap mass and I_vac (sum to 1)."""
        c, g, a, n = self.pooled()
        d = float(c.sum() + sum(g.values()) + sum(a.values()) + n) + self.W
        return {"m": c / d, "glut": {A: v / d for A, v in g.items()},
                "amb": {A: v / d for A, v in a.items()}, "gap": n / d, "I_vac": self.W / d}

    def T(self) -> np.ndarray:
        m = self.masses()
        T = m["m"].copy()
        for A, v in m["glut"].items():
            for i in A:
                T[i] += v
        return T

    def F(self) -> np.ndarray:
        m = self.masses()
        F = m["m"].sum() - m["m"]
        for A, v in m["glut"].items():
            for i in range(self.K):
                if A - {i}:
                    F[i] += v
        return F

    def components(self) -> dict:
        c, g, a, n = self.pooled()
        N = float(c.sum() + sum(g.values()) + sum(a.values()) + n)
        return {
            "T": self.T(), "F": self.F(), "I_vac": self.W / (N + self.W),
            "I_con": multinomial_i2(np.array(_pool_groups(_deduplicate(self.sources))))
            if self.sources else 0.0,
            "I_glut": sum(g.values()) / N if N > 0 else 0.0,
            "I_amb": sum(a.values()) / N if N > 0 else 0.0,
            "I_gap": n / N if N > 0 else 0.0,
        }

    # Views in subjective logic ----------------------------------------------------------
    def to_subjective(self) -> tuple[np.ndarray, float]:
        """Josang's multinomial opinion (b_1..b_K, u) of the pooled evidence. It has no
        glut, ambiguity or gap type: a glut or an ambiguous observation over A is split
        equally among the outcomes of A, and a gap is no evidence."""
        c, g, a, _ = self.pooled()
        r = c.copy()
        for A, v in list(g.items()) + list(a.items()):
            for i in A:
                r[i] += v / len(A)
        d = r.sum() + self.W
        return r / d, self.W / d

    def to_hyper(self) -> tuple[np.ndarray, float, float]:
        """Josang's hyper-opinion, summarised as (singleton beliefs, total belief on
        composite sets, u). Ambiguous observations keep their composite set; a glut has
        no hyper-opinion counterpart and is split equally; a gap is no evidence."""
        c, g, a, _ = self.pooled()
        r = c.copy()
        for A, v in g.items():
            for i in A:
                r[i] += v / len(A)
        comp = float(sum(a.values()))
        d = r.sum() + comp + self.W
        return r / d, comp / d, self.W / d
