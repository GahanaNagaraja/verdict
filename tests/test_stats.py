import numpy as np
import pytest

from verdict_ab.simulate import ExperimentConfig, simulate_conversion_experiment
from verdict_ab.stats import two_proportion_ztest


def _split(df):
    control = df.loc[df["variant"] == "control", "converted"].to_numpy()
    treatment = df.loc[df["variant"] == "treatment", "converted"].to_numpy()
    return control, treatment


def test_identical_groups_have_no_effect():
    data = np.array([0, 1, 0, 0, 1])
    result = two_proportion_ztest(data, data)
    assert result.absolute_effect == 0
    assert result.p_value == pytest.approx(1.0)


def test_known_values():
    control = np.array([1] * 100 + [0] * 900)  # 10%
    treatment = np.array([1] * 150 + [0] * 850)  # 15%
    result = two_proportion_ztest(control, treatment)
    assert result.absolute_effect == pytest.approx(0.05)
    assert result.relative_effect == pytest.approx(0.5)
    assert result.ci_low < 0.05 < result.ci_high
    assert result.p_value < 0.01


def test_empty_group_raises():
    with pytest.raises(ValueError):
        two_proportion_ztest(np.array([]), np.array([1, 0]))


def test_aa_false_positive_rate_is_about_five_percent():
    """With no true effect, about 5% of tests should be 'significant'."""
    n_sims = 1_000
    false_positives = 0
    for seed in range(n_sims):
        config = ExperimentConfig(n_users=2_000, relative_lift=0.0, seed=seed)
        control, treatment = _split(simulate_conversion_experiment(config))
        if two_proportion_ztest(control, treatment).p_value < 0.05:
            false_positives += 1
    rate = false_positives / n_sims
    assert 0.03 <= rate <= 0.07, f"false positive rate was {rate:.3f}"


def test_detects_a_real_effect():
    """With a large true effect and enough users, the test should usually find it."""
    n_sims = 200
    detected = 0
    for seed in range(n_sims):
        config = ExperimentConfig(n_users=20_000, relative_lift=0.20, seed=seed)
        control, treatment = _split(simulate_conversion_experiment(config))
        if two_proportion_ztest(control, treatment).p_value < 0.05:
            detected += 1
    assert detected / n_sims > 0.9
