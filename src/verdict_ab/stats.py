"""Statistical tests for A/B experiments."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


@dataclass(frozen=True)
class TestResult:
    """Result of comparing treatment against control."""

    control_mean: float
    treatment_mean: float
    absolute_effect: float
    ci_low: float
    ci_high: float
    p_value: float

    @property
    def relative_effect(self) -> float:
        if self.control_mean == 0:
            return float("nan")
        return self.absolute_effect / self.control_mean


def two_proportion_ztest(
    control: ArrayLike, treatment: ArrayLike, alpha: float = 0.05
) -> TestResult:
    """Compare conversion rates (arrays of 0/1) between two groups."""
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    n_c, n_t = c.size, t.size
    if n_c == 0 or n_t == 0:
        raise ValueError("both groups need at least one user")

    p_c, p_t = c.mean(), t.mean()
    diff = p_t - p_c

    # p-value: assume no difference, so pool both groups into one rate.
    p_pool = (c.sum() + t.sum()) / (n_c + n_t)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    if se_pool == 0:
        p_value = 1.0
    else:
        z = diff / se_pool
        p_value = float(2 * stats.norm.sf(abs(z)))

    # Confidence interval: use each group's own rate.
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    z_crit = stats.norm.ppf(1 - alpha / 2)

    return TestResult(
        control_mean=float(p_c),
        treatment_mean=float(p_t),
        absolute_effect=float(diff),
        ci_low=float(diff - z_crit * se),
        ci_high=float(diff + z_crit * se),
        p_value=p_value,
    )
