from verdict_ab.checks import srm_check
from verdict_ab.decision import Decision, Guardrail, make_decision
from verdict_ab.sequential import Look
from verdict_ab.stats import TestResult as FixedResult


def _result(effect, low, high, p):
    return FixedResult(
        control_mean=0.10,
        treatment_mean=0.10 + effect,
        absolute_effect=effect,
        ci_low=low,
        ci_high=high,
        p_value=p,
    )


WIN = _result(0.012, 0.004, 0.020, 0.003)
LOSS = _result(-0.012, -0.020, -0.004, 0.003)
FLAT = _result(0.002, -0.006, 0.010, 0.6)


def test_clear_win_ships():
    report = make_decision("Conversion", WIN)
    assert report.decision is Decision.SHIP


def test_clear_loss_does_not_ship():
    report = make_decision("Conversion", LOSS)
    assert report.decision is Decision.DONT_SHIP


def test_unclear_result_keeps_running():
    report = make_decision("Conversion", FLAT)
    assert report.decision is Decision.KEEP_RUNNING


def test_lower_is_better_metric():
    # Load time went down significantly: that is a win.
    report = make_decision("Load time (s)", LOSS, higher_is_better=False)
    assert report.decision is Decision.SHIP


def test_srm_overrides_everything():
    report = make_decision("Conversion", WIN, srm=srm_check(5_000, 5_500))
    assert report.decision is Decision.FIX_DATA
    assert "cannot be trusted" in report.summary


def test_harmed_guardrail_blocks_a_win():
    refunds_up = Guardrail("Refund rate", WIN, higher_is_better=False)
    report = make_decision("Conversion", WIN, guardrails=[refunds_up])
    assert report.decision is Decision.DONT_SHIP
    assert "Refund rate" in report.summary


def test_safe_guardrail_allows_a_win():
    refunds_flat = Guardrail("Refund rate", FLAT, higher_is_better=False)
    report = make_decision("Conversion", WIN, guardrails=[refunds_flat])
    assert report.decision is Decision.SHIP


def test_guardrail_direction():
    assert Guardrail("Revenue", LOSS, higher_is_better=True).harmed
    assert not Guardrail("Revenue", WIN, higher_is_better=True).harmed
    assert Guardrail("Load time", WIN, higher_is_better=False).harmed
    assert not Guardrail("Load time", FLAT, higher_is_better=False).harmed


def test_secondary_metrics_are_corrected_and_only_noted():
    secondary = {f"metric_{i}": FLAT for i in range(9)}
    secondary["wishlist_clicks"] = _result(0.01, 0.001, 0.02, 0.03)
    report = make_decision("Conversion", FLAT, secondary=secondary)
    assert report.decision is Decision.KEEP_RUNNING
    assert "No secondary metric is significant" in report.summary


def test_works_with_sequential_look():
    look = Look(
        n_control=5_000,
        n_treatment=5_000,
        absolute_effect=0.012,
        p_value=0.01,
        ci_low=0.002,
        ci_high=0.022,
    )
    assert make_decision("Conversion", look).decision is Decision.SHIP
