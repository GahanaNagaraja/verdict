"""Trust checks that should pass before reading any experiment result."""

from dataclasses import dataclass

from scipy import stats


@dataclass(frozen=True)
class SRMResult:
    """Result of a sample ratio mismatch check."""

    n_control: int
    n_treatment: int
    expected_treatment_share: float
    observed_treatment_share: float
    p_value: float
    is_mismatch: bool


def srm_check(
    n_control: int,
    n_treatment: int,
    expected_treatment_share: float = 0.5,
    threshold: float = 0.001,
) -> SRMResult:
    """Check whether users were split between variants as planned.

    A very small p-value means the split is too far from the plan to be
    chance, which usually points to a bug in assignment or logging.
    The strict threshold (0.001) avoids false alarms, as is common practice.
    """
    if n_control < 0 or n_treatment < 0:
        raise ValueError("user counts cannot be negative")
    if not 0 < expected_treatment_share < 1:
        raise ValueError("expected_treatment_share must be between 0 and 1")
    total = n_control + n_treatment
    if total == 0:
        raise ValueError("there must be at least one user")

    expected = [
        total * (1 - expected_treatment_share),
        total * expected_treatment_share,
    ]
    _, p_value = stats.chisquare([n_control, n_treatment], f_exp=expected)

    return SRMResult(
        n_control=n_control,
        n_treatment=n_treatment,
        expected_treatment_share=expected_treatment_share,
        observed_treatment_share=n_treatment / total,
        p_value=float(p_value),
        is_mismatch=bool(p_value < threshold),
    )
