"""Sequential testing: check results as often as you like, safely.

A normal A/B test assumes you look at the result once, at the end.
Checking it every day and stopping at the first "significant" result
pushes the false-positive rate far above 5%. The mixture sequential
probability ratio test (mSPRT) gives "always-valid" p-values and
confidence intervals that stay correct however often you look.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats


@dataclass(frozen=True)
class Look:
    """The state of the experiment at one check-in."""

    n_control: int
    n_treatment: int
    absolute_effect: float
    p_value: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class SequentialResult:
    """All check-ins, and the first one where the result became significant."""

    looks: list[Look]
    stopped_at_look: int | None  # 1-based; None means never significant

    @property
    def significant(self) -> bool:
        return self.stopped_at_look is not None

    @property
    def final(self) -> Look:
        return self.looks[-1]


def msprt_likelihood_ratio(diff: float, variance: float, mixture_sd: float) -> float:
    """Evidence for a real effect versus no effect, given what we've seen so far.

    diff: observed treatment minus control
    variance: variance of that difference (shrinks as users arrive)
    mixture_sd: rough size of effect you expect, in the metric's units
    """
    if variance <= 0:
        return 1.0
    tau2 = mixture_sd**2
    log_lr = 0.5 * np.log(variance / (variance + tau2)) + (
        diff**2 * tau2 / (2 * variance * (variance + tau2))
    )
    return float(np.exp(min(log_lr, 700.0)))  # cap to avoid overflow


def _look_sizes(n_total: int, n_looks: int) -> np.ndarray:
    if n_looks < 1:
        raise ValueError("n_looks must be at least 1")
    return np.linspace(n_total / n_looks, n_total, n_looks).astype(int)


def _cumulative_group_stats(values: np.ndarray, in_group: np.ndarray, sizes):
    """Count, mean and variance of one group after the first `size` users."""
    y = np.where(in_group, values, 0.0)
    n = np.cumsum(in_group)[sizes - 1]
    s1 = np.cumsum(y)[sizes - 1]
    s2 = np.cumsum(y**2)[sizes - 1]
    if np.any(n < 2):
        raise ValueError("each group needs at least two users at the first look")
    mean = s1 / n
    var = np.clip((s2 - s1**2 / n) / (n - 1), 0.0, None)
    return n, mean, var


def _prepare(values: ArrayLike, is_treatment: ArrayLike):
    y = np.asarray(values, dtype=float)
    t = np.asarray(is_treatment, dtype=bool)
    if y.size != t.size:
        raise ValueError("values and is_treatment must have the same length")
    return y, t


def sequential_test(
    values: ArrayLike,
    is_treatment: ArrayLike,
    *,
    mixture_sd: float,
    n_looks: int = 20,
    alpha: float = 0.05,
) -> SequentialResult:
    """Run an mSPRT over users in the order they arrived.

    values: one metric value per user, in arrival order
    is_treatment: True for treatment users, False for control
    mixture_sd: roughly the effect size you expect, in metric units
        (e.g. 0.01 for a 1 percentage-point change in conversion).
    """
    if mixture_sd <= 0:
        raise ValueError("mixture_sd must be positive")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    y, t = _prepare(values, is_treatment)
    sizes = _look_sizes(y.size, n_looks)
    n_c, mean_c, var_c = _cumulative_group_stats(y, ~t, sizes)
    n_t, mean_t, var_t = _cumulative_group_stats(y, t, sizes)

    tau2 = mixture_sd**2
    looks: list[Look] = []
    stopped_at: int | None = None
    p_running, low_running, high_running = 1.0, -np.inf, np.inf

    for i in range(len(sizes)):
        diff = float(mean_t[i] - mean_c[i])
        v = float(var_c[i] / n_c[i] + var_t[i] / n_t[i])

        lr = msprt_likelihood_ratio(diff, v, mixture_sd)
        p_running = min(p_running, 1.0 / lr)

        if v > 0:
            radius = np.sqrt(
                v * (v + tau2) / tau2 * (np.log((v + tau2) / v) - 2 * np.log(alpha))
            )
            low_running = max(low_running, diff - radius)
            high_running = min(high_running, diff + radius)

        looks.append(
            Look(
                n_control=int(n_c[i]),
                n_treatment=int(n_t[i]),
                absolute_effect=diff,
                p_value=float(min(p_running, 1.0)),
                ci_low=float(low_running),
                ci_high=float(high_running),
            )
        )
        if stopped_at is None and p_running <= alpha:
            stopped_at = i + 1

    return SequentialResult(looks=looks, stopped_at_look=stopped_at)


def naive_peeking_rejects(
    values: ArrayLike,
    is_treatment: ArrayLike,
    *,
    n_looks: int = 20,
    alpha: float = 0.05,
) -> bool:
    """What a team would conclude if it ran an ordinary test at every look
    and stopped at the first p < alpha. Used to show why peeking is unsafe."""
    y, t = _prepare(values, is_treatment)
    sizes = _look_sizes(y.size, n_looks)
    n_c, mean_c, var_c = _cumulative_group_stats(y, ~t, sizes)
    n_t, mean_t, var_t = _cumulative_group_stats(y, t, sizes)
    se = np.sqrt(var_c / n_c + var_t / n_t)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (mean_t - mean_c) / se, 0.0)
    p_values = 2 * stats.norm.sf(np.abs(z))
    return bool(np.any(p_values < alpha))
