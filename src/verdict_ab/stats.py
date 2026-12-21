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


def welch_ttest(
    control: ArrayLike, treatment: ArrayLike, alpha: float = 0.05
) -> TestResult:
    """Compare means of a continuous metric (e.g. revenue per user).

    Welch's t-test does not assume both groups have the same variance,
    which is rarely true for revenue-type metrics.
    """
    c = np.asarray(control, dtype=float)
    t = np.asarray(treatment, dtype=float)
    n_c, n_t = c.size, t.size
    if n_c < 2 or n_t < 2:
        raise ValueError("both groups need at least two users")

    mean_c, mean_t = c.mean(), t.mean()
    diff = mean_t - mean_c

    # Each group's variance of its mean (ddof=1 = sample variance).
    v_c = c.var(ddof=1) / n_c
    v_t = t.var(ddof=1) / n_t
    se = np.sqrt(v_c + v_t)

    if se == 0:
        return TestResult(
            float(mean_c), float(mean_t), float(diff), float(diff), float(diff), 1.0
        )

    # Welch-Satterthwaite degrees of freedom.
    df = (v_c + v_t) ** 2 / (v_c**2 / (n_c - 1) + v_t**2 / (n_t - 1))
    t_stat = diff / se
    p_value = float(2 * stats.t.sf(abs(t_stat), df))
    t_crit = stats.t.ppf(1 - alpha / 2, df)

    return TestResult(
        control_mean=float(mean_c),
        treatment_mean=float(mean_t),
        absolute_effect=float(diff),
        ci_low=float(diff - t_crit * se),
        ci_high=float(diff + t_crit * se),
        p_value=p_value,
    )


def _ratio_and_variance(numerator: np.ndarray, denominator: np.ndarray):
    """Ratio of sums and its delta-method variance for one group."""
    n = numerator.size
    mean_x, mean_y = numerator.mean(), denominator.mean()
    if mean_y == 0:
        raise ValueError("denominator must not sum to zero")
    var_x = numerator.var(ddof=1)
    var_y = denominator.var(ddof=1)
    cov_xy = np.cov(numerator, denominator, ddof=1)[0, 1]

    ratio = mean_x / mean_y
    variance = (
        var_x / mean_y**2
        - 2 * mean_x * cov_xy / mean_y**3
        + mean_x**2 * var_y / mean_y**4
    ) / n
    return ratio, variance


def delta_method_ratio_test(
    control_numerator: ArrayLike,
    control_denominator: ArrayLike,
    treatment_numerator: ArrayLike,
    treatment_denominator: ArrayLike,
    alpha: float = 0.05,
) -> TestResult:
    """Compare a ratio metric such as clicks per session.

    Users are randomised, but the metric is measured per session, so
    sessions from the same user are not independent. The delta method
    gives the correct standard error by working at the user level.
    Inputs are per-user totals (e.g. each user's clicks and sessions).
    """
    x_c = np.asarray(control_numerator, dtype=float)
    y_c = np.asarray(control_denominator, dtype=float)
    x_t = np.asarray(treatment_numerator, dtype=float)
    y_t = np.asarray(treatment_denominator, dtype=float)
    if x_c.size != y_c.size or x_t.size != y_t.size:
        raise ValueError("numerator and denominator must have the same length")
    if x_c.size < 2 or x_t.size < 2:
        raise ValueError("both groups need at least two users")

    r_c, var_c = _ratio_and_variance(x_c, y_c)
    r_t, var_t = _ratio_and_variance(x_t, y_t)
    diff = r_t - r_c
    se = np.sqrt(var_c + var_t)

    if se == 0:
        p_value = 1.0
    else:
        p_value = float(2 * stats.norm.sf(abs(diff / se)))
    z_crit = stats.norm.ppf(1 - alpha / 2)

    return TestResult(
        control_mean=float(r_c),
        treatment_mean=float(r_t),
        absolute_effect=float(diff),
        ci_low=float(diff - z_crit * se),
        ci_high=float(diff + z_crit * se),
        p_value=p_value,
    )
