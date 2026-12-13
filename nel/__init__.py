"""Neutrosophic Evidential Logic (NEL)."""
from .opinion import (
    DEFAULT_W,
    NELOpinion,
    SourceEvidence,
    averaging_fusion,
    cumulative_fusion,
    deduplicate,
    pool_groups,
    trust_discount_subjective,
    degree_of_conflict,
    from_subjective,
    heterogeneity_i2,
    sl_mean_conflict,
    opinion_distance,
    subjective_to_evidence,
    tf_to_subjective,
)

__all__ = [
    "DEFAULT_W",
    "NELOpinion",
    "SourceEvidence",
    "averaging_fusion",
    "cumulative_fusion",
    "deduplicate",
    "pool_groups",
    "trust_discount_subjective",
    "degree_of_conflict",
    "from_subjective",
    "heterogeneity_i2",
    "sl_mean_conflict",
    "opinion_distance",
    "subjective_to_evidence",
    "tf_to_subjective",
]
__version__ = "0.3.0"
