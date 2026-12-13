"""Neutrosophic evidential opinions with provenance (model v2).

An opinion keeps, for every source k, counts of *typed* observations in
Belnap-Dunn FOUR plus a reliability weight w_k in [0, 1]:

    n_t  told true only       (crisp evidence for x)
    n_f  told false only      (crisp evidence against x)
    n_b  told both            (glut)
    n_n  told neither         (gap)

Effective counts are w_k times the raw counts. With fused counts t, f, g, n,
N = t + f + g + n and prior weight W:

    masses        m_t = t/(N+W), m_f = f/(N+W), m_g = g/(N+W), m_n = n/(N+W)
    I_vac         W/(N+W)                      m_t + m_f + m_g + m_n + I_vac = 1
    T, F          m_t + m_g, m_f + m_g         positive / negative measures
                                               (Belnap-Dunn +/- probabilities)
    I_glut        g/N                          invariant to evidence volume
    I_gap         n/N                          invariant to evidence volume
    I_con         I^2 heterogeneity of the sources' crisp proportions
                  t_k/(t_k+f_k) (Higgins & Thompson 2002)

Each observation is counted once: a glut is not added to both sides. Randomness
(a fair coin) is not intrinsic indeterminacy: it appears as balanced crisp
observations, T ~ F, I_con ~ 0, I_glut = I_gap = 0.

Model v1 used saturating measures T = r/(r+W), F = s/(s+W) with r = t + g,
s = f + g. They are kept as ``saturating_tf`` because Proposition 1' (the exact
map to subjective logic) is stated for them, but they are not used as features:
with W = 2 both saturate near 1 and stop discriminating.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Iterable, Sequence

DEFAULT_W = 2.0  # non-informative prior weight of a binomial opinion (Josang 2016)
BASE_RATE = 0.5


@dataclass(frozen=True)
class SourceEvidence:
    """Typed observation counts contributed by one source."""

    n_t: float = 0.0
    n_f: float = 0.0
    n_b: float = 0.0
    n_n: float = 0.0
    weight: float = 1.0
    name: str = ""
    # Provenance (adopted from the Codex package, 2026-09-24):
    #   origin: identity of the underlying evidence. Sources that share a non-empty
    #           origin report the SAME observations (e.g., one document retrieved
    #           twice) and are counted once.
    #   group:  dependency group. Sources in the same non-empty group are not
    #           independent (e.g., two outlets copying one wire story); their
    #           evidence is pooled into one unit before I_con is computed.
    origin: str = ""
    group: str = ""

    def __post_init__(self) -> None:
        for attr in ("n_t", "n_f", "n_b", "n_n"):
            if getattr(self, attr) < 0:
                raise ValueError(f"{attr} must be non-negative")
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError("weight must lie in [0, 1]")

    @property
    def t(self) -> float:
        return self.weight * self.n_t

    @property
    def f(self) -> float:
        return self.weight * self.n_f

    @property
    def b(self) -> float:
        return self.weight * self.n_b

    @property
    def n(self) -> float:
        return self.weight * self.n_n

    @property
    def crisp(self) -> float:
        return self.t + self.f

    @property
    def total(self) -> float:
        return self.t + self.f + self.b + self.n

    def scaled(self, factor: float) -> "SourceEvidence":
        """Multiply the raw counts (not the weight) by ``factor``."""
        return replace(self, n_t=self.n_t * factor, n_f=self.n_f * factor,
                       n_b=self.n_b * factor, n_n=self.n_n * factor)


def deduplicate(sources: Sequence[SourceEvidence]) -> list[SourceEvidence]:
    """Count evidence with the same non-empty origin once: among duplicates keep
    the source with the largest weight (the first one on ties). Sources without
    an origin are kept as they are."""
    best: dict[str, SourceEvidence] = {}
    out: list[SourceEvidence] = []
    for s in sources:
        if not s.origin:
            out.append(s)
        elif s.origin not in best or s.weight > best[s.origin].weight:
            best[s.origin] = s
    return out + list(best.values())


def pool_groups(sources: Sequence[SourceEvidence]) -> list[SourceEvidence]:
    """Merge the sources of each non-empty dependency group into one unit whose
    counts are the group's effective counts (weight 1). Ungrouped sources stay."""
    groups: dict[str, list[SourceEvidence]] = {}
    out: list[SourceEvidence] = []
    for s in sources:
        (groups.setdefault(s.group, []) if s.group else out).append(s)
    for g, members in groups.items():
        out.append(SourceEvidence(sum(m.t for m in members), sum(m.f for m in members),
                                  sum(m.b for m in members), sum(m.n for m in members), 1.0, name=f"group:{g}"))
    return out


def heterogeneity_i2(sources: Sequence[SourceEvidence]) -> float:
    """I^2 = max(0, (Q - df) / Q) for the crisp proportions p_k = t_k / (t_k + f_k).

    Q = sum_k c_k (p_k - p)^2 / (p (1 - p)), c_k = t_k + f_k, p the pooled
    proportion, df = (number of sources with c_k > 0) - 1. Sources without crisp
    evidence do not enter. Returns 0 when fewer than two sources have crisp
    evidence or when the pooled proportion is 0 or 1 (no variability at all).
    """
    active = [s for s in sources if s.crisp > 0]
    if len(active) < 2:
        return 0.0
    c_tot = sum(s.crisp for s in active)
    p = sum(s.t for s in active) / c_tot
    if p <= 0.0 or p >= 1.0:
        return 0.0
    q = sum(s.crisp * (s.t / s.crisp - p) ** 2 for s in active) / (p * (1 - p))
    df = len(active) - 1
    return max(0.0, (q - df) / q) if q > 0 else 0.0


def degree_of_conflict(a: SourceEvidence, b: SourceEvidence, W: float = DEFAULT_W) -> float:
    """Josang's degree of conflict DC = PD * CC between two binomial opinions
    built from the crisp counts of each source (used by the SL+DC baseline)."""
    ua = W / (a.crisp + W)
    ub = W / (b.crisp + W)
    pa = a.t / (a.crisp + W) + BASE_RATE * ua
    pb = b.t / (b.crisp + W) + BASE_RATE * ub
    return abs(pa - pb) * (1.0 - ua) * (1.0 - ub)


@dataclass(frozen=True)
class NELOpinion:
    """A neutrosophic evidential opinion about a single proposition x."""

    sources: tuple[SourceEvidence, ...] = field(default_factory=tuple)
    W: float = DEFAULT_W

    def __post_init__(self) -> None:
        if self.W <= 0:
            raise ValueError("W must be positive")
        object.__setattr__(self, "sources", tuple(self.sources))

    @classmethod
    def from_counts(cls, n_t: float = 0.0, n_f: float = 0.0, n_b: float = 0.0, n_n: float = 0.0,
                    W: float = DEFAULT_W, name: str = "") -> "NELOpinion":
        return cls((SourceEvidence(n_t, n_f, n_b, n_n, 1.0, name),), W)

    @classmethod
    def from_sources(cls, sources: Iterable[SourceEvidence], W: float = DEFAULT_W) -> "NELOpinion":
        return cls(tuple(sources), W)

    @classmethod
    def vacuous(cls, W: float = DEFAULT_W) -> "NELOpinion":
        return cls((), W)

    # Fused counts -----------------------------------------------------------------------
    @property
    def effective_sources(self) -> list[SourceEvidence]:
        """Sources after counting duplicated evidence (same origin) once."""
        return deduplicate(self.sources)

    def _sum(self, attr: str) -> float:
        return float(sum(getattr(src, attr) for src in self.effective_sources))

    @property
    def t(self) -> float:
        return self._sum("t")

    @property
    def f(self) -> float:
        return self._sum("f")

    @property
    def g(self) -> float:
        return self._sum("b")

    @property
    def n(self) -> float:
        return self._sum("n")

    @property
    def N(self) -> float:
        return self._sum("total")

    # Components --------------------------------------------------------------------------
    def masses(self) -> tuple[float, float, float, float, float]:
        """(m_t, m_f, m_g, m_n, I_vac); sums to 1."""
        d = self.N + self.W
        return self.t / d, self.f / d, self.g / d, self.n / d, self.W / d

    @property
    def T(self) -> float:
        m_t, _, m_g, _, _ = self.masses()
        return m_t + m_g

    @property
    def F(self) -> float:
        _, m_f, m_g, _, _ = self.masses()
        return m_f + m_g

    @property
    def I_vac(self) -> float:
        return self.W / (self.N + self.W)

    @property
    def I_glut(self) -> float:
        return self.g / self.N if self.N > 0 else 0.0

    @property
    def I_gap(self) -> float:
        return self.n / self.N if self.N > 0 else 0.0

    @property
    def I_int(self) -> float:
        return self.I_glut + self.I_gap

    @property
    def I_int_known(self) -> bool:
        """False when there is no observation at all: I_glut, I_gap and I_int are then
        undefined (reported as 0 for arithmetic convenience, not as a measured 0)."""
        return self.N > 0

    @property
    def I_con(self) -> float:
        """I^2 over independent units: duplicates removed, dependency groups pooled."""
        return heterogeneity_i2(pool_groups(self.effective_sources))

    def components(self) -> dict[str, float]:
        return {"T": self.T, "F": self.F, "I_vac": self.I_vac, "I_con": self.I_con,
                "I_glut": self.I_glut, "I_gap": self.I_gap, "I_int": self.I_int}

    # Views in other formalisms -----------------------------------------------------------
    def to_subjective(self) -> tuple[float, float, float]:
        """Binomial SL opinion of the pooled evidence. SL has no glut or gap type:
        a glut is encoded as half an observation for and half against, a gap as no
        evidence (the encoding that keeps the observation count unchanged)."""
        r = self.t + self.g / 2
        s = self.f + self.g / 2
        d = r + s + self.W
        return r / d, s / d, self.W / d

    def to_dunn(self) -> tuple[float, float, float, float]:
        """Belnap-Dunn 4-partition (belief, disbelief, conflict, uncertainty):
        (m_t, m_f, m_g, m_n + I_vac). Positive measure T = belief + conflict and
        negative measure F = disbelief + conflict, as in the 4-probabilities."""
        m_t, m_f, m_g, m_n, vac = self.masses()
        return m_t, m_f, m_g, m_n + vac

    def saturating_tf(self) -> tuple[float, float]:
        """Model v1 measures r/(r+W), s/(s+W) with r = t + g, s = f + g."""
        r, s = self.t + self.g, self.f + self.g
        return r / (r + self.W), s / (s + self.W)

    def projected_probability(self, base_rate: float = BASE_RATE) -> float:
        b, _, u = self.to_subjective()
        return b + base_rate * u

    # Transformations -----------------------------------------------------------------------
    def discount(self, w: float) -> "NELOpinion":
        """Evidence-scaling discount: every source weight is multiplied by w.
        This is not Josang's trust-discount operator on opinions."""
        if not 0.0 <= w <= 1.0:
            raise ValueError("w must lie in [0, 1]")
        return NELOpinion(tuple(replace(src, weight=src.weight * w) for src in self.sources), self.W)

    def scaled(self, factor: float) -> "NELOpinion":
        """Multiply every raw count by ``factor`` (same evidence, more of it)."""
        return NELOpinion(tuple(src.scaled(factor) for src in self.sources), self.W)

    def negation(self) -> "NELOpinion":
        """Opinion about not-x: told-true and told-false counts swap; gluts and gaps
        are unchanged (a glut about x is a glut about not-x; likewise a gap)."""
        return NELOpinion(tuple(replace(s, n_t=s.n_f, n_f=s.n_t) for s in self.sources), self.W)


def trust_discount_subjective(op: NELOpinion, trust: tuple[float, float, float],
                              trust_base_rate: float = BASE_RATE) -> tuple[float, float, float]:
    """Josang's trust discount applied to the SL image of ``op``: with
    p = b_T + a_T u_T the projected probability of the trust opinion (b_T, d_T, u_T),
    the result is (p b, p d, 1 - p (b + d)). Distinct from the evidence-scaling
    ``NELOpinion.discount``; the two coincide only when p is 0 or 1."""
    bt, dt, ut = trust
    if min(bt, dt, ut) < 0 or abs(bt + dt + ut - 1) > 1e-9:
        raise ValueError("trust must be a valid (b, d, u) opinion")
    p = bt + trust_base_rate * ut
    b, d, _ = op.to_subjective()
    return p * b, p * d, 1.0 - p * (b + d)


def cumulative_fusion(*opinions: NELOpinion) -> NELOpinion:
    """Pool the sources of all opinions, keeping provenance."""
    if not opinions:
        raise ValueError("need at least one opinion")
    W = opinions[0].W
    if any(op.W != W for op in opinions):
        raise ValueError("all opinions must share W")
    return NELOpinion(tuple(src for op in opinions for src in op.sources), W)


def averaging_fusion(*opinions: NELOpinion) -> NELOpinion:
    """Pool the sources after scaling each opinion's evidence by 1/len(opinions),
    so the fused counts are the means of the inputs' counts."""
    if not opinions:
        raise ValueError("need at least one opinion")
    k = len(opinions)
    return cumulative_fusion(*(op.scaled(1.0 / k) for op in opinions))


def sl_mean_conflict(op: NELOpinion) -> float:
    """Mean pairwise Josang degree of conflict between the sources."""
    pairs = list(combinations(op.effective_sources, 2))
    if not pairs:
        return 0.0
    return sum(degree_of_conflict(a, b, op.W) for a, b in pairs) / len(pairs)


# Mappings --------------------------------------------------------------------------------------

def tf_to_subjective(T: float, F: float) -> tuple[float, float, float]:
    """Exact map from the v1 saturating measures (T, F) to SL (b, d, u)
    (Proposition 1'): b = T(1-F)/(1-TF), d = F(1-T)/(1-TF), u = (1-T)(1-F)/(1-TF)."""
    denom = 1.0 - T * F
    if denom <= 0:
        raise ValueError("T = F = 1 has no subjective-logic image")
    return T * (1 - F) / denom, F * (1 - T) / denom, (1 - T) * (1 - F) / denom


def subjective_to_evidence(b: float, d: float, u: float, W: float = DEFAULT_W) -> tuple[float, float]:
    """Inverse evidence mapping of subjective logic: r = W b / u, s = W d / u."""
    if u <= 0:
        raise ValueError("dogmatic opinions (u = 0) have infinite evidence")
    return W * b / u, W * d / u


def from_subjective(b: float, d: float, u: float, W: float = DEFAULT_W) -> NELOpinion:
    r, s = subjective_to_evidence(b, d, u, W)
    return NELOpinion.from_counts(n_t=r, n_f=s, W=W)


def opinion_distance(x: Sequence[float], y: Sequence[float]) -> float:
    return float(sum((a - b) ** 2 for a, b in zip(x, y, strict=True)) ** 0.5)
