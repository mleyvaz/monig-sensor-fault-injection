"""Feature vectors that each formalism exposes for the same evidence.

The design is a 2 x 2 factorial over what a formalism keeps:

                         no provenance     provenance (per-source)
    untyped (t/f only)   SL                SL_I2  (SL + I^2 across sources)
    typed (t/f/b/n)      Dunn4             NEL    (Dunn4 + I^2)

plus SL_DC (SL + Josang's mean degree of conflict), an alternative provenance
baseline. NEL is, by construction, the union of Dunn4 and SL_I2; the factorial
shows what each factor contributes. The regime classifier downstream is
identical for all methods.
"""
from __future__ import annotations

import numpy as np

from .opinion import NELOpinion, sl_mean_conflict

METHODS = ("SL", "Dunn4", "SL_I2", "SL_DC", "NEL")


def features(op: NELOpinion, method: str) -> np.ndarray:
    if method == "SL":
        return np.array(op.to_subjective())
    if method == "Dunn4":
        return np.array(op.to_dunn())
    if method == "SL_I2":
        return np.array([*op.to_subjective(), op.I_con])
    if method == "SL_DC":
        return np.array([*op.to_subjective(), sl_mean_conflict(op)])
    if method == "NEL":
        c = op.components()
        return np.array([c["T"], c["F"], c["I_vac"], c["I_con"], c["I_glut"], c["I_gap"]])
    raise ValueError(f"unknown method {method!r}")


def feature_matrix(opinions: list[NELOpinion], method: str) -> np.ndarray:
    return np.vstack([features(op, method) for op in opinions])
