"""Why peeking breaks A/B tests. Run: uv run python notebooks/peeking_demo.py"""

import numpy as np

from verdict_ab.sequential import naive_peeking_rejects, sequential_test
from verdict_ab.simulate import ExperimentConfig, simulate_conversion_experiment

N_SIMS = 1_000
N_LOOKS = 20  # e.g. checking once a day for 20 days
MIXTURE_SD = 0.01


def arrival_data(seed, relative_lift):
    config = ExperimentConfig(n_users=20_000, relative_lift=relative_lift, seed=seed)
    df = simulate_conversion_experiment(config)
    return df["converted"].to_numpy(), (df["variant"] == "treatment").to_numpy()


naive_fp, msprt_fp = 0, 0
for seed in range(N_SIMS):
    y, t = arrival_data(seed, relative_lift=0.0)
    naive_fp += naive_peeking_rejects(y, t, n_looks=N_LOOKS)
    msprt_fp += sequential_test(
        y, t, mixture_sd=MIXTURE_SD, n_looks=N_LOOKS
    ).significant

detected, stop_looks = 0, []
for seed in range(N_SIMS):
    y, t = arrival_data(seed, relative_lift=0.2)
    result = sequential_test(y, t, mixture_sd=MIXTURE_SD, n_looks=N_LOOKS)
    if result.significant:
        detected += 1
        stop_looks.append(result.stopped_at_look)

print(f"A/A experiments (no real effect), {N_LOOKS} looks each, {N_SIMS} runs")
print(f"  False positives, naive peeking:  {naive_fp / N_SIMS:.1%}")
print(f"  False positives, mSPRT:          {msprt_fp / N_SIMS:.1%}")
print(f"Experiments with a real +20% lift, {N_SIMS} runs")
print(f"  Detected by mSPRT:               {detected / N_SIMS:.1%}")
print(f"  Average look when it stopped:    {np.mean(stop_looks):.1f} of {N_LOOKS}")
