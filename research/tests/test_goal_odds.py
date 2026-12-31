import numpy as np
import pytest

from futures_research.goal_odds import best_volatility, five_years

DAYS = 5 * 247
NOISE = np.random.default_rng(1).standard_normal((1_000, DAYS))


def test_stop_ends_trading_at_the_drawdown_limit() -> None:
    falling = five_years(0.0, 0.5, np.full((1, DAYS), -1.0))
    assert falling["p_stop"] == 1.0
    assert falling["median"] == pytest.approx(0.65, abs=0.03)


def test_steady_gain_reaches_the_goal_without_stopping() -> None:
    rising = five_years(0.0, 0.2, np.full((1, DAYS), 1.0))
    assert rising["p_goal"] == 1.0
    assert rising["p_stop"] == 0.0


def test_better_strategies_have_better_odds() -> None:
    odds = [best_volatility(sharpe, NOISE)["p_goal"] for sharpe in (0.0, 1.0, 2.0)]
    assert odds == sorted(odds)
    assert odds[0] < 0.1
