"""Turn statistical results into a plain-English ship decision."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from verdict_ab.checks import SRMResult
from verdict_ab.multiple import benjamini_hochberg


class EffectEstimate(Protocol):
    """Anything with an effect, interval and p-value.

    Both TestResult (fixed tests) and Look (sequential tests) fit this.
    """

    absolute_effect: float
    ci_low: float
    ci_high: float
    p_value: float


class Decision(str, Enum):
    SHIP = "ship"
    DONT_SHIP = "don't ship"
    KEEP_RUNNING = "keep running"
    FIX_DATA = "fix the data first"


@dataclass(frozen=True)
class Guardrail:
    """A metric that must not get worse, such as load time or refunds."""

    name: str
    result: EffectEstimate
    higher_is_better: bool = True

    @property
    def harmed(self) -> bool:
        """True if the whole confidence interval is on the 'worse' side of zero."""
        if self.higher_is_better:
            return self.result.ci_high < 0
        return self.result.ci_low > 0


@dataclass(frozen=True)
class DecisionReport:
    decision: Decision
    reasons: list[str]
    notes: list[str]

    @property
    def summary(self) -> str:
        lines = [f"Decision: {self.decision.value.upper()}"]
        lines += [f"- {reason}" for reason in self.reasons]
        lines += [f"Note: {note}" for note in self.notes]
        return "\n".join(lines)


def _describe(name: str, r: EffectEstimate) -> str:
    return (
        f"{name} changed by {r.absolute_effect:+.4g} "
        f"(95% CI {r.ci_low:+.4g} to {r.ci_high:+.4g}, p = {r.p_value:.3g})"
    )


def make_decision(
    primary_name: str,
    primary: EffectEstimate,
    *,
    higher_is_better: bool = True,
    srm: SRMResult | None = None,
    guardrails: Sequence[Guardrail] = (),
    secondary: Mapping[str, EffectEstimate] | None = None,
    alpha: float = 0.05,
) -> DecisionReport:
    """Apply simple, explicit rules in order of importance.

    1. Broken randomisation (SRM)       -> fix the data first
    2. Any guardrail significantly worse -> don't ship
    3. Primary metric significantly better -> ship
    4. Primary metric significantly worse  -> don't ship
    5. Otherwise                          -> keep running
    Secondary metrics are corrected with Benjamini-Hochberg and reported
    as notes only: they never decide the outcome on their own.
    """
    reasons: list[str] = []
    notes: list[str] = []

    if secondary:
        names = list(secondary)
        bh = benjamini_hochberg([secondary[n].p_value for n in names], alpha=alpha)
        winners = [n for n, sig in zip(names, bh.significant, strict=True) if sig]
        if winners:
            notes.append(
                "Secondary metrics still significant after correction: "
                + ", ".join(winners)
            )
        else:
            notes.append(
                "No secondary metric is significant after correcting "
                f"for testing {len(names)} metrics."
            )

    if srm is not None and srm.is_mismatch:
        reasons.append(
            f"Sample ratio mismatch: {srm.observed_treatment_share:.1%} of users "
            f"were in treatment, expected {srm.expected_treatment_share:.1%} "
            f"(p = {srm.p_value:.2g}). Results cannot be trusted."
        )
        return DecisionReport(Decision.FIX_DATA, reasons, notes)

    harmed = [g for g in guardrails if g.harmed]
    if harmed:
        for g in harmed:
            reasons.append("Guardrail got worse: " + _describe(g.name, g.result))
        reasons.append(_describe(primary_name, primary))
        return DecisionReport(Decision.DONT_SHIP, reasons, notes)

    reasons.append(_describe(primary_name, primary))
    if guardrails:
        reasons.append(f"No guardrail got worse ({len(guardrails)} checked).")

    significant = primary.p_value <= alpha
    improved = (primary.absolute_effect > 0) == higher_is_better
    if significant and improved:
        return DecisionReport(Decision.SHIP, reasons, notes)
    if significant:
        reasons.append(f"{primary_name} got significantly worse.")
        return DecisionReport(Decision.DONT_SHIP, reasons, notes)

    reasons.append(
        "Not enough evidence yet. Keep running, or if the planned sample size "
        "is reached, treat the effect as too small to matter."
    )
    return DecisionReport(Decision.KEEP_RUNNING, reasons, notes)
