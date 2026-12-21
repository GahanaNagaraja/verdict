"""How many users does CUPED save? Run: uv run python notebooks/cuped_demo.py"""

import numpy as np

from verdict_ab.cuped import cuped_ttest
from verdict_ab.simulate import ExperimentConfig, simulate_conversion_experiment
from verdict_ab.stats import welch_ttest

N_SIMS = 500
plain_widths, cuped_widths, reductions = [], [], []
plain_wins, cuped_wins = 0, 0

for seed in range(N_SIMS):
    config = ExperimentConfig(
        n_users=10_000,
        relative_lift=0.10,
        user_concentration=2.0,
        pre_period_weeks=12,
        seed=seed,
    )
    df = simulate_conversion_experiment(config)
    c = df[df["variant"] == "control"]
    t = df[df["variant"] == "treatment"]

    plain = welch_ttest(c["converted"], t["converted"])
    out = cuped_ttest(
        c["converted"], c["pre_conversions"], t["converted"], t["pre_conversions"]
    )

    plain_widths.append(plain.ci_high - plain.ci_low)
    cuped_widths.append(out.result.ci_high - out.result.ci_low)
    reductions.append(out.variance_reduction)
    plain_wins += plain.p_value < 0.05
    cuped_wins += out.result.p_value < 0.05

width_ratio = np.mean(cuped_widths) / np.mean(plain_widths)
print(f"Simulated experiments:         {N_SIMS} (true lift +10%)")
print(f"Average variance reduction:    {np.mean(reductions):.1%}")
print(f"Confidence interval narrower:  {1 - width_ratio:.1%}")
print(f"Users needed for same power:   {1 - width_ratio**2:.1%} fewer")
print(f"Real effect detected, plain:   {plain_wins / N_SIMS:.1%}")
print(f"Real effect detected, CUPED:   {cuped_wins / N_SIMS:.1%}")
