from itertools import pairwise

import numpy as np
import pytest

from verdict_ab.sequential import (
    msprt_likelihood_ratio,
    naive_peeking_rejects,
    sequential_test,
)
from verdict_ab.simulate import ExperimentConfig, simulate_conversion_experiment

MIXTURE_SD = 0.01  # expect effects of about 1 percentage point


def _arrival_data(seed, n_users=10_000, relative_lift=0.0):
    config = ExperimentConfig(n_users=n_users, relative_lift=relative_lift, seed=seed)
    df = simulate_conversion_experiment(config)
    return df["converted"].to_numpy(), (df["variant"] == "treatment").to_numpy()


def test_more_evidence_gives_bigger_likelihood_ratio():
    small = msprt_likelihood_ratio(diff=0.005, variance=1e-5, mixture_sd=MIXTURE_SD)
    large = msprt_likelihood_ratio(diff=0.02, variance=1e-5, mixture_sd=MIXTURE_SD)
    assert large > small


def test_no_difference_gives_no_evidence():
    assert msprt_likelihood_ratio(0.0, 1e-5, MIXTURE_SD) < 1


def test_p_value_never_goes_up():
    y, t = _arrival_data(seed=3, relative_lift=0.1)
    p_values = [
        look.p_value for look in sequential_test(y, t, mixture_sd=MIXTURE_SD).looks
    ]
    assert all(later <= earlier for earlier, later in pairwise(p_values))


def test_confidence_interval_never_widens():
    y, t = _arrival_data(seed=4)
    looks = sequential_test(y, t, mixture_sd=MIXTURE_SD).looks
    widths = [look.ci_high - look.ci_low for look in looks]
    assert all(later <= earlier + 1e-12 for earlier, later in pairwise(widths))


def test_naive_peeking_inflates_false_positives():
    """Looking 20 times at an A/A test 'finds' an effect far more than 5% of the time."""
    n_sims = 1_000
    rate = np.mean(
        [naive_peeking_rejects(*_arrival_data(seed)) for seed in range(n_sims)]
    )
    assert rate > 0.15


def test_msprt_keeps_false_positives_at_or_below_five_percent():
    n_sims = 1_000
    rate = np.mean(
        [
            sequential_test(*_arrival_data(seed), mixture_sd=MIXTURE_SD).significant
            for seed in range(n_sims)
        ]
    )
    assert rate <= 0.06


def test_msprt_detects_a_real_effect():
    n_sims = 200
    detected = np.mean(
        [
            sequential_test(
                *_arrival_data(seed, n_users=40_000, relative_lift=0.2),
                mixture_sd=MIXTURE_SD,
            ).significant
            for seed in range(n_sims)
        ]
    )
    assert detected > 0.8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mixture_sd": 0.0},
        {"mixture_sd": 0.01, "n_looks": 0},
        {"mixture_sd": 0.01, "alpha": 1.5},
    ],
)
def test_invalid_settings_raise(kwargs):
    y, t = _arrival_data(seed=0, n_users=1_000)
    with pytest.raises(ValueError):
        sequential_test(y, t, **kwargs)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        sequential_test([0, 1, 0], [True, False], mixture_sd=MIXTURE_SD)
