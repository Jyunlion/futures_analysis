import numpy as np
import pytest

from futures_research.goal_odds import best_leverage, one_year

NOISE = np.random.default_rng(1).standard_normal((4_000, 247))


def test_stop_ends_the_year_at_half_of_the_peak() -> None:
    falling = one_year(0.0, 1.0, np.full((1, 247), -1.0))
    assert falling["p_stop"] == 1.0
    assert falling["median"] == pytest.approx(0.5, abs=0.04)


def test_steady_gain_reaches_the_goal_without_stopping() -> None:
    rising = one_year(0.0, 1.6, np.full((1, 247), 1.0))
    assert rising["p_triple"] == 1.0
    assert rising["p_stop"] == 0.0


def test_better_strategies_have_better_odds() -> None:
    odds = [best_leverage(sharpe, NOISE)["p_triple"] for sharpe in (0.0, 1.0, 2.0)]
    assert odds == sorted(odds)
    assert odds[0] < 0.1
