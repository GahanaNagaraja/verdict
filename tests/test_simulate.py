import pytest

from verdict_ab.simulate import ExperimentConfig, simulate_conversion_experiment


def test_output_has_expected_columns_and_rows():
    df = simulate_conversion_experiment(ExperimentConfig(n_users=1_000, seed=1))
    assert list(df.columns) == ["user_id", "variant", "converted", "pre_conversions"]
    assert len(df) == 1_000


def test_same_seed_gives_same_data():
    config = ExperimentConfig(n_users=500, seed=42)
    df1 = simulate_conversion_experiment(config)
    df2 = simulate_conversion_experiment(config)
    assert df1.equals(df2)


def test_conversion_rate_close_to_base_rate():
    config = ExperimentConfig(n_users=200_000, base_rate=0.10, seed=7)
    df = simulate_conversion_experiment(config)
    assert df["converted"].mean() == pytest.approx(0.10, abs=0.005)


def test_treatment_share_close_to_requested():
    config = ExperimentConfig(n_users=100_000, treatment_share=0.5, seed=3)
    df = simulate_conversion_experiment(config)
    assert (df["variant"] == "treatment").mean() == pytest.approx(0.5, abs=0.01)


def test_true_lift_shows_up_in_data():
    config = ExperimentConfig(n_users=400_000, relative_lift=0.20, seed=11)
    df = simulate_conversion_experiment(config)
    rates = df.groupby("variant")["converted"].mean()
    observed_lift = rates["treatment"] / rates["control"] - 1
    assert observed_lift == pytest.approx(0.20, abs=0.03)


def test_pre_period_predicts_conversion():
    df = simulate_conversion_experiment(ExperimentConfig(n_users=50_000, seed=5))
    assert df["pre_conversions"].corr(df["converted"]) > 0.05


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"n_users": 0},
        {"base_rate": 1.5},
        {"relative_lift": -1.0},
        {"treatment_share": 0.0},
        {"user_concentration": -1.0},
    ],
)
def test_invalid_config_raises(bad_kwargs):
    with pytest.raises(ValueError):
        ExperimentConfig(**bad_kwargs)
