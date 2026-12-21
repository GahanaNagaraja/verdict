import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from verdict_ab.multiple import benjamini_hochberg


def test_matches_statsmodels():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=30) ** 2
    ours = benjamini_hochberg(p)
    reject, adjusted, _, _ = multipletests(p, method="fdr_bh")
    assert ours.adjusted_p_values == pytest.approx(list(adjusted))
    assert ours.significant == list(reject)


def test_small_worked_example():
    # Sorted: 0.01*4/1=0.04, 0.02*4/2=0.04, 0.03*4/3=0.04, 0.5*4/4=0.5
    result = benjamini_hochberg([0.5, 0.01, 0.03, 0.02])
    assert result.adjusted_p_values == pytest.approx([0.5, 0.04, 0.04, 0.04])
    assert result.significant == [False, True, True, True]


def test_keeps_original_order():
    result = benjamini_hochberg([0.9, 0.001])
    assert result.significant == [False, True]


def test_bh_stops_false_wins_across_many_metrics():
    """20 metrics with no real effect: without correction, most experiments
    show at least one 'significant' metric; with BH, about 5% do."""
    rng = np.random.default_rng(1)
    n_sims, n_metrics = 2_000, 20
    naive, corrected = 0, 0
    for _ in range(n_sims):
        p = rng.uniform(size=n_metrics)
        naive += np.any(p < 0.05)
        corrected += any(benjamini_hochberg(p).significant)
    assert naive / n_sims > 0.5
    assert corrected / n_sims <= 0.07


@pytest.mark.parametrize("bad", [[], [1.2], [-0.1], [float("nan")]])
def test_invalid_p_values_raise(bad):
    with pytest.raises(ValueError):
        benjamini_hochberg(bad)
