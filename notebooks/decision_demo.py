"""See a full decision report. Run: uv run python notebooks/decision_demo.py"""

from verdict_ab.checks import srm_check
from verdict_ab.decision import Guardrail, make_decision
from verdict_ab.simulate import ExperimentConfig, simulate_conversion_experiment
from verdict_ab.stats import two_proportion_ztest

config = ExperimentConfig(n_users=40_000, relative_lift=0.10, seed=7)
df = simulate_conversion_experiment(config)
control = df.loc[df["variant"] == "control", "converted"]
treatment = df.loc[df["variant"] == "treatment", "converted"]

conversion = two_proportion_ztest(control, treatment)
srm = srm_check(len(control), len(treatment))

# A made-up guardrail: refund rate, where lower is better.
refunds = two_proportion_ztest([1] * 200 + [0] * 19_800, [1] * 210 + [0] * 19_790)

report = make_decision(
    "Conversion rate",
    conversion,
    srm=srm,
    guardrails=[Guardrail("Refund rate", refunds, higher_is_better=False)],
)
print(report.summary)
