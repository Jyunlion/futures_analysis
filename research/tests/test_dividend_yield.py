from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from futures_research.dividend_yield import assess, paid_yield, scale_to_drawdown, with_yield_score
from futures_research.outcomes import MAX_DRAWDOWN
from futures_research.trend_hedge import Legs, statistics

MONTH = date(2010, 5, 1)
DECIDED = date(2010, 5, 10)
CALENDAR = pl.DataFrame({"month": [MONTH], "decided": [DECIDED]})
PRICES = pl.DataFrame({"stock_id": ["a", "b"], "date": [DECIDED] * 2, "close": [50.0, 20.0]})


def test_yield_counts_only_the_past_year_and_missing_payers_get_zero() -> None:
    dividends = pl.DataFrame(
        {
            "stock_id": ["a"] * 4,
            "date": [
                DECIDED - timedelta(days=365),
                DECIDED - timedelta(days=364),
                DECIDED,
                DECIDED + timedelta(days=1),
            ],
            "dividend": [8.0, 1.0, 2.0, 16.0],
        }
    )
    measured = paid_yield(dividends, PRICES, CALENDAR).sort("stock_id")
    assert measured["yield"].to_list() == pytest.approx([3.0 / 50.0, 0.0])


def test_three_ranks_count_equally() -> None:
    scored = pl.DataFrame(
        {"month": [MONTH] * 2, "stock_id": ["a", "b"], "surprise": [1.0, 2.0], "calmness": [0.5, 1.0]}
    )
    yields = pl.DataFrame({"month": [MONTH] * 2, "stock_id": ["a", "b"], "yield": [0.1, 0.0]})
    three_way = with_yield_score(scored, yields)["three_way"].to_list()
    assert three_way == pytest.approx([2.0 / 3, 2.5 / 3])


def test_scale_lands_on_the_drawdown_limit_and_never_adds_leverage() -> None:
    falling = np.full(60, -0.02)
    scale = scale_to_drawdown(falling)
    assert statistics(falling * scale)["max_drawdown"] == pytest.approx(MAX_DRAWDOWN, abs=1e-6)
    assert scale_to_drawdown(np.array([0.01, -0.01])) == 1.0


def test_validation_is_not_loaded_without_an_improvement() -> None:
    flat = np.tile([-0.01, 0.01], 200)
    days = pl.Series([MONTH + timedelta(days=number) for number in range(400)])
    legs = Legs(days, flat, flat, flat, flat, np.arange(400) % 40 < 20, 0.0002)

    def forbidden() -> Any:
        raise AssertionError("validation was loaded")

    assert "validation" not in assess(legs, forbidden)
