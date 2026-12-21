"""Corrections for testing many metrics in the same experiment."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class BHResult:
    """Benjamini-Hochberg adjusted p-values, in the same order as the input."""

    adjusted_p_values: list[float]
    significant: list[bool]


def benjamini_hochberg(p_values: ArrayLike, alpha: float = 0.05) -> BHResult:
    """Control the false discovery rate when checking many metrics at once.

    Steps:
    1. Sort the p-values from smallest to largest (rank 1 = smallest).
    2. Adjusted p = p * (number of metrics) / rank.
    3. Going from the largest rank down, never let an adjusted p-value be
       bigger than the one ranked after it (keeps the order consistent).
    A metric is significant if its adjusted p-value is at most alpha.
    """
    p = np.asarray(p_values, dtype=float)
    if p.size == 0:
        raise ValueError("need at least one p-value")
    if np.any((p < 0) | (p > 1)) or np.any(np.isnan(p)):
        raise ValueError("p-values must be between 0 and 1")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    m = p.size
    order = np.argsort(p)
    ranks = np.arange(1, m + 1)
    scaled = p[order] * m / ranks
    adjusted_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    adjusted_sorted = np.clip(adjusted_sorted, 0.0, 1.0)

    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    return BHResult(
        adjusted_p_values=[float(x) for x in adjusted],
        significant=[bool(x <= alpha) for x in adjusted],
    )
