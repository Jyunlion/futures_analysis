from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from futures_research.trend_hedge import (
    HEDGE,
    TREND_WINDOW,
    Legs,
    account_returns,
    assess,
    basket_path,
    combined_returns,
    weak_market,
)

DAYS = [date(2010, 1, 12) + timedelta(days=number) for number in range(3)]


def prices(rows: list[tuple[str, int, float, float, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        [(name, DAYS[day], opened, closed, factor) for name, day, opened, closed, factor in rows],
        schema=["stock_id", "date", "open", "close", "factor"],
        orient="row",
    )


def basket(names: list[str], affected: list[bool]) -> pl.DataFrame:
    return pl.DataFrame({"stock_id": names, "corporate_action": affected})


def test_path_enters_at_the_open_leaves_at_the_open_and_restores_dividends() -> None:
    window = prices([("a", 0, 100.0, 110.0, 9.0), ("a", 1, 100.0, 99.0, 1.1), ("a", 2, 120.0, 500.0, 1.0)])
    path = basket_path(basket(["a"], [False]), window, DAYS[0], DAYS[2])
    assert path["value"].to_list() == pytest.approx([1.1, 0.99 * 1.1, 1.2 * 1.1])


def test_suspended_stock_keeps_its_last_price_and_corporate_actions_are_left_out() -> None:
    window = prices(
        [
            ("a", 0, 100.0, 100.0, 1.0),
            ("a", 1, 100.0, 120.0, 1.0),
            ("b", 0, 10.0, 11.0, 1.0),
            ("c", 0, 1.0, 9.0, 1.0),
        ]
    )
    path = basket_path(basket(["a", "b", "c"], [False, False, True]), window, DAYS[0], DAYS[2])
    assert path["value"].to_list() == pytest.approx([1.05, 1.15])


def test_change_of_basket_day_holds_both_the_old_exit_and_the_new_entry() -> None:
    old = pl.DataFrame({"date": DAYS[:2], "value": [1.0, 1.1]})
    new = pl.DataFrame({"date": DAYS[1:], "value": [1.2, 1.2]})
    daily = account_returns([old, new], np.array([0.0, 0.01]), exposure=1.0)
    assert daily["growth"].to_list() == pytest.approx([0.0, 1.1 * 1.2 * 0.99 - 1, 0.0])


def test_weak_market_needs_a_full_window_and_uses_only_past_prices() -> None:
    values = [100.0] * TREND_WINDOW + [90.0, 200.0]
    index = pl.DataFrame({"date": [DAYS[0] + timedelta(days=n) for n in range(len(values))], "price": values})
    assert weak_market(index)["weak"].to_list() == [False, True, False]


def test_position_changes_pay_cost() -> None:
    combined = combined_returns(
        np.zeros(3), np.array([0.0, 0.1, 0.1]), np.array([False, True, False]), 0.0, 0.001
    )
    assert combined.tolist() == pytest.approx([0.0, HEDGE * 0.1 - 0.0008, -0.0008])


def test_validation_is_not_loaded_when_the_hedge_fails_in_training() -> None:
    falling = np.tile([-0.02, 0.01], 200)
    legs = Legs(
        pl.Series([DAYS[0] + timedelta(days=n) for n in range(400)]),
        falling,
        falling,
        falling,
        falling,
        np.arange(400) % 40 < 20,
        0.0002,
    )

    def forbidden() -> Any:
        raise AssertionError("validation was loaded")

    assert "validation" not in assess(legs, forbidden)
