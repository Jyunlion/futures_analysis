from datetime import date

import numpy as np
import polars as pl
import pytest

from futures_research.revenue_surprise import long_short, roll_calendar, surprises, window_returns

DAYS = pl.date_range(date(2020, 6, 1), date(2020, 9, 30), eager=True)
WEEKDAYS = DAYS.filter(DAYS.dt.weekday() <= 5)


def held_bars(prices: dict[date, float], volume: int = 200) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "date": day,
                "futures_id": "CDF",
                "stock_id": "2330",
                "contract_month": "202007",
                "open": price,
                "close": price,
                "settlement": price,
                "volume": volume,
            }
            for day, price in prices.items()
        ]
    )


NO_DIVIDEND = pl.DataFrame(schema={"stock_id": pl.String, "date": pl.Date, "factor": pl.Float64})


def test_calendar_enters_next_contract_the_day_before_expiry() -> None:
    first = roll_calendar(WEEKDAYS).row(0, named=True)
    assert first["decided"] == date(2020, 6, 15)
    assert first["entry"] == date(2020, 6, 16)
    assert first["exit"] == date(2020, 7, 14)
    assert first["contract_month"] == "202007"


def test_surprise_uses_only_earlier_months_for_its_reference() -> None:
    months = pl.date_range(date(2015, 1, 1), date(2018, 6, 1), "1mo", eager=True)
    noise = np.random.default_rng(3).normal(0, 10, len(months))
    revenue = pl.DataFrame(
        {"stock_id": "2330", "date": months, "revenue": (1000 + noise).round().astype(int)}
    )
    before = surprises(revenue)
    changed = revenue.with_columns(
        pl.when(pl.col("date") == months[-1]).then(5000).otherwise("revenue").alias("revenue")
    )
    after = surprises(changed)
    assert before[:-1].equals(after[:-1])
    assert after["surprise"][-1] > 50


def test_window_return_restores_dividends_and_flags_corporate_actions() -> None:
    calendar = roll_calendar(WEEKDAYS)[:1]
    days = WEEKDAYS.filter(WEEKDAYS.is_between(date(2020, 6, 16), date(2020, 7, 14)))
    prices = {day: (100.0 if day < date(2020, 7, 1) else 95.0) for day in days}
    dividend = pl.DataFrame({"stock_id": ["2330"], "date": [date(2020, 7, 1)], "factor": [100 / 95]})
    paid = window_returns(held_bars(prices), calendar, dividend).row(0, named=True)
    assert paid["return"] == pytest.approx(0.0)
    assert not paid["corporate_action"]
    assert paid["cost"] == pytest.approx(2 * 0.00022 + 0.5 / 100 + 0.1 / 95)
    halved = {day: price / (1 if day < date(2020, 7, 1) else 2) for day, price in prices.items()}
    assert window_returns(held_bars(halved), calendar, NO_DIVIDEND)["corporate_action"].to_list() == [True]


def test_untraded_entry_is_not_filled() -> None:
    calendar = roll_calendar(WEEKDAYS)[:1]
    assert window_returns(held_bars({date(2020, 6, 16): 100.0}, volume=0), calendar, NO_DIVIDEND).is_empty()


def test_long_short_buys_the_highest_scores() -> None:
    scores = np.arange(10.0)
    returns = np.where(scores >= 8, 0.10, np.where(scores < 2, -0.04, 9.0))
    costs = np.full(10, 0.01)
    assert long_short(scores, returns, costs, 0.0) == pytest.approx(0.07)
    assert long_short(scores, returns, costs, 1.0) == pytest.approx(0.06)
