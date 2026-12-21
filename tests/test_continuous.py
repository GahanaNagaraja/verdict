import numpy as np
import pytest
from scipy import stats

from verdict_ab.stats import delta_method_ratio_test, welch_ttest


def _revenue(rng, n, mean_shift=0.0):
    """Skewed revenue per user: most spend little, a few spend a lot."""
    return rng.lognormal(mean=3.0 + mean_shift, sigma=1.0, size=n)


def _sessions_and_clicks(rng, n):
    """Per-user sessions and clicks; each user has their own click rate."""
    sessions = 1 + rng.poisson(4, size=n)
    click_rate = rng.beta(2, 8, size=n)
    clicks = rng.binomial(sessions, click_rate)
    return clicks, sessions


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    control = _revenue(rng, 300)
    treatment = _revenue(rng, 500, mean_shift=0.1)
    ours = welch_ttest(control, treatment)
    expected = stats.ttest_ind(treatment, control, equal_var=False)
    assert ours.p_value == pytest.approx(expected.pvalue, rel=1e-6)


def test_welch_aa_false_positive_rate():
    false_positives = 0
    n_sims = 1_000
    for seed in range(n_sims):
        rng = np.random.default_rng(seed)
        result = welch_ttest(_revenue(rng, 1_000), _revenue(rng, 1_000))
        if result.p_value < 0.05:
            false_positives += 1
    assert 0.03 <= false_positives / n_sims <= 0.07


def test_welch_too_few_users_raises():
    with pytest.raises(ValueError):
        welch_ttest([1.0], [1.0, 2.0])


def test_delta_method_ratio_is_ratio_of_sums():
    result = delta_method_ratio_test([1, 3], [2, 4], [2, 2], [4, 4])
    assert result.control_mean == pytest.approx(4 / 6)
    assert result.treatment_mean == pytest.approx(0.5)


def test_delta_method_matches_bootstrap():
    """The delta-method standard error should agree with a brute-force bootstrap."""
    rng = np.random.default_rng(42)
    n = 2_000
    x_c, y_c = _sessions_and_clicks(rng, n)
    x_t, y_t = _sessions_and_clicks(rng, n)

    result = delta_method_ratio_test(x_c, y_c, x_t, y_t)
    delta_se = (result.ci_high - result.ci_low) / (2 * stats.norm.ppf(0.975))

    n_boot = 2_000
    idx_c = rng.integers(0, n, size=(n_boot, n))
    idx_t = rng.integers(0, n, size=(n_boot, n))
    boot_c = x_c[idx_c].sum(axis=1) / y_c[idx_c].sum(axis=1)
    boot_t = x_t[idx_t].sum(axis=1) / y_t[idx_t].sum(axis=1)
    bootstrap_se = (boot_t - boot_c).std(ddof=1)

    assert delta_se == pytest.approx(bootstrap_se, rel=0.1)


def test_delta_method_aa_coverage():
    """With no true effect, the 95% interval should contain zero about 95% of the time."""
    covered = 0
    n_sims = 500
    for seed in range(n_sims):
        rng = np.random.default_rng(seed)
        x_c, y_c = _sessions_and_clicks(rng, 1_000)
        x_t, y_t = _sessions_and_clicks(rng, 1_000)
        result = delta_method_ratio_test(x_c, y_c, x_t, y_t)
        if result.ci_low <= 0 <= result.ci_high:
            covered += 1
    assert 0.92 <= covered / n_sims <= 0.98


def test_delta_method_length_mismatch_raises():
    with pytest.raises(ValueError):
        delta_method_ratio_test([1, 2], [1], [1, 2], [1, 2])
