import pytest

from verdict_ab.checks import srm_check
from verdict_ab.simulate import ExperimentConfig, simulate_conversion_experiment


def test_perfect_split_has_no_mismatch():
    result = srm_check(5_000, 5_000)
    assert result.p_value == pytest.approx(1.0)
    assert not result.is_mismatch


def test_large_imbalance_is_flagged():
    result = srm_check(5_000, 5_500)
    assert result.is_mismatch


def test_uneven_planned_split_is_respected():
    result = srm_check(7_000, 3_000, expected_treatment_share=0.3)
    assert not result.is_mismatch


def test_simulated_experiments_rarely_flag_srm():
    flagged = 0
    for seed in range(200):
        df = simulate_conversion_experiment(ExperimentConfig(n_users=10_000, seed=seed))
        n_t = int((df["variant"] == "treatment").sum())
        if srm_check(len(df) - n_t, n_t).is_mismatch:
            flagged += 1
    assert flagged <= 2


@pytest.mark.parametrize(
    "args",
    [(-1, 10, 0.5), (10, 10, 0.0), (10, 10, 1.0), (0, 0, 0.5)],
)
def test_invalid_inputs_raise(args):
    with pytest.raises(ValueError):
        srm_check(*args)
