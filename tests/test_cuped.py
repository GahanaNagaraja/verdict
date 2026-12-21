import numpy as np
import pytest

from verdict_ab.cuped import cuped_adjust, cuped_ttest
from verdict_ab.simulate import ExperimentConfig, simulate_conversion_experiment
from verdict_ab.stats import welch_ttest

# Users who differ a lot and a long history make pre-period data predictive.
PREDICTIVE = {"user_concentration": 2.0, "pre_period_weeks": 12}


def _groups(df):
    c = df[df["variant"] == "control"]
    t = df[df["variant"] == "treatment"]
    return (
        c["converted"].to_numpy(),
        c["pre_conversions"].to_numpy(),
        t["converted"].to_numpy(),
        t["pre_conversions"].to_numpy(),
    )


def test_theta_recovers_known_slope():
    rng = np.random.default_rng(0)
    x = rng.normal(size=50_000)
    y = 3.0 * x + rng.normal(size=50_000)
    _, theta = cuped_adjust(y, x)
    assert theta == pytest.approx(3.0, abs=0.02)


def test_perfect_covariate_removes_all_variance():
    x = np.arange(100, dtype=float)
    adjusted, _ = cuped_adjust(2 * x + 5, x)
    assert adjusted.var() == pytest.approx(0.0, abs=1e-9)


def test_variance_reduction_matches_correlation_squared():
    config = ExperimentConfig(n_users=100_000, seed=1, **PREDICTIVE)
    df = simulate_conversion_experiment(config)
    out = cuped_ttest(*_groups(df))
    corr = df["converted"].corr(df["pre_conversions"])
    assert out.variance_reduction == pytest.approx(corr**2, abs=0.01)
    assert out.variance_reduction > 0.15


def test_cuped_narrows_confidence_interval():
    config = ExperimentConfig(n_users=20_000, relative_lift=0.1, seed=2, **PREDICTIVE)
    c_y, c_x, t_y, t_x = _groups(simulate_conversion_experiment(config))
    plain = welch_ttest(c_y, t_y)
    cuped = cuped_ttest(c_y, c_x, t_y, t_x).result
    assert (cuped.ci_high - cuped.ci_low) < (plain.ci_high - plain.ci_low)


def test_cuped_aa_false_positive_rate():
    false_positives = 0
    n_sims = 1_000
    for seed in range(n_sims):
        config = ExperimentConfig(n_users=2_000, seed=seed, **PREDICTIVE)
        out = cuped_ttest(*_groups(simulate_conversion_experiment(config)))
        if out.result.p_value < 0.05:
            false_positives += 1
    assert 0.03 <= false_positives / n_sims <= 0.07


def test_cuped_estimate_is_unbiased():
    """On average, CUPED should find the true effect, just with less noise."""
    base_rate, lift = 0.10, 0.10
    estimates = []
    for seed in range(300):
        config = ExperimentConfig(
            n_users=5_000,
            base_rate=base_rate,
            relative_lift=lift,
            seed=seed,
            **PREDICTIVE,
        )
        out = cuped_ttest(*_groups(simulate_conversion_experiment(config)))
        estimates.append(out.result.absolute_effect)
    assert np.mean(estimates) == pytest.approx(base_rate * lift, abs=0.001)


def test_constant_covariate_raises():
    with pytest.raises(ValueError):
        cuped_adjust([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        cuped_ttest([1, 0], [1], [1, 0], [1, 2])
