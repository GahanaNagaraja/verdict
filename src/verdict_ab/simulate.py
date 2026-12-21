"""Simulate A/B experiments where the true effect is known."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExperimentConfig:
    """Settings for one simulated conversion experiment."""

    n_users: int = 10_000
    base_rate: float = 0.10  # average conversion rate in control
    relative_lift: float = 0.0  # true effect, e.g. 0.05 = +5%
    treatment_share: float = 0.5  # fraction of users in treatment
    user_concentration: float = 20.0  # lower = users differ more from each other
    pre_period_weeks: int = 4  # weeks of history used for pre_conversions
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.n_users <= 0:
            raise ValueError("n_users must be positive")
        if not 0 < self.base_rate < 1:
            raise ValueError("base_rate must be between 0 and 1")
        if self.relative_lift <= -1:
            raise ValueError("relative_lift must be greater than -1")
        if not 0 < self.treatment_share < 1:
            raise ValueError("treatment_share must be between 0 and 1")
        if self.user_concentration <= 0:
            raise ValueError("user_concentration must be positive")


def simulate_conversion_experiment(config: ExperimentConfig) -> pd.DataFrame:
    """Return one row per user with variant, conversion and pre-period history."""
    rng = np.random.default_rng(config.seed)
    n = config.n_users

    # Each user has their own underlying propensity to convert.
    alpha = config.base_rate * config.user_concentration
    beta = (1 - config.base_rate) * config.user_concentration
    propensity = rng.beta(alpha, beta, size=n)

    # Past behaviour comes from the same propensity, so it predicts the future.
    pre_conversions = rng.binomial(config.pre_period_weeks, propensity)

    # Random assignment, then apply the true effect to treatment users only.
    is_treatment = rng.random(n) < config.treatment_share
    multiplier = np.where(is_treatment, 1.0 + config.relative_lift, 1.0)
    conversion_prob = np.clip(propensity * multiplier, 0.0, 1.0)
    converted = rng.random(n) < conversion_prob

    return pd.DataFrame(
        {
            "user_id": np.arange(n),
            "variant": np.where(is_treatment, "treatment", "control"),
            "converted": converted.astype(int),
            "pre_conversions": pre_conversions,
        }
    )
