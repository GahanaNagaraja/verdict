"""CUPED: use pre-experiment data to reduce noise in A/B tests."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from verdict_ab.stats import TestResult, welch_ttest


@dataclass(frozen=True)
class CupedResult:
    """CUPED-adjusted comparison plus how much noise it removed."""

    result: TestResult
    theta: float
    variance_reduction: float  # 0.3 means 30% less variance


def cuped_adjust(metric: ArrayLike, covariate: ArrayLike) -> tuple[np.ndarray, float]:
    """Remove the part of the metric that the pre-period covariate predicts.

    adjusted = metric - theta * (covariate - mean(covariate))
    theta = cov(metric, covariate) / var(covariate)
    Pass both groups together so theta and the mean are shared.
    """
    y = np.asarray(metric, dtype=float)
    x = np.asarray(covariate, dtype=float)
    if y.size != x.size:
        raise ValueError("metric and covariate must have the same length")
    if y.size < 2:
        raise ValueError("need at least two users")
    var_x = x.var(ddof=1)
    if var_x == 0:
        raise ValueError("covariate has no variation, so CUPED cannot help")

    theta = float(np.cov(y, x, ddof=1)[0, 1] / var_x)
    adjusted = y - theta * (x - x.mean())
    return adjusted, theta


def cuped_ttest(
    control_metric: ArrayLike,
    control_covariate: ArrayLike,
    treatment_metric: ArrayLike,
    treatment_covariate: ArrayLike,
    alpha: float = 0.05,
) -> CupedResult:
    """Welch t-test on CUPED-adjusted values.

    The covariate must be measured before the experiment started,
    otherwise the treatment could have changed it and bias the result.
    """
    y_c = np.asarray(control_metric, dtype=float)
    y_t = np.asarray(treatment_metric, dtype=float)
    x_c = np.asarray(control_covariate, dtype=float)
    x_t = np.asarray(treatment_covariate, dtype=float)
    if y_c.size != x_c.size or y_t.size != x_t.size:
        raise ValueError("metric and covariate must have the same length")

    y_all = np.concatenate([y_c, y_t])
    x_all = np.concatenate([x_c, x_t])
    adjusted, theta = cuped_adjust(y_all, x_all)
    adj_c, adj_t = adjusted[: y_c.size], adjusted[y_c.size :]

    var_raw = y_all.var(ddof=1)
    variance_reduction = 0.0 if var_raw == 0 else 1 - adjusted.var(ddof=1) / var_raw

    return CupedResult(
        result=welch_ttest(adj_c, adj_t, alpha=alpha),
        theta=theta,
        variance_reduction=float(variance_reduction),
    )
