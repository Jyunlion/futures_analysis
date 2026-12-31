from datetime import date

import numpy as np
import polars as pl
import pytest

from futures_research.revenue_surprise import (
    decision_calendar,
    dividend_factors,
    evaluate_period,
    holding_returns,
    liquid,
    replication_verdict,
    spread_return,
    surprises,
)

DAYS = pl.date_range(date(2020, 6, 1), date(2020, 9, 30), eager=True)
WEEKDAYS = DAYS.filter(DAYS.dt.weekday() <= 5)
CALENDAR = decision_calendar(WEEKDAYS)
NO_DIVIDEND = pl.DataFrame(schema={"stock_id": pl.String, "date": pl.Date, "factor": pl.Float64})


def price_bars(prices: dict[date, float]) -> pl.DataFrame:
    bars = pl.DataFrame(
        [{"date": day, "stock_id": "2330", "open": price, "close": price} for day, price in prices.items()]
    )
    return bars.with_columns(pl.col("close").diff().fill_null(0.0).alias("change"))


def test_decision_waits_for_the_deadline_and_trades_the_next_session() -> None:
    rows = CALENDAR.rows(named=True)
    assert rows[0]["decided"] == date(2020, 6, 10)
    assert rows[0]["entry"] == date(2020, 6, 11)
    assert rows[2]["decided"] == date(2020, 8, 10)
    assert rows[0]["exit"] == rows[1]["entry"] == date(2020, 7, 13)


def test_surprise_uses_only_earlier_growth_as_reference() -> None:
    months = pl.date_range(date(2015, 1, 1), date(2018, 6, 1), interval="1mo", eager=True)
    revenue = [100 + index % 3 for index in range(len(months))]
    frame = pl.DataFrame({"stock_id": ["2330"] * len(months), "date": months, "revenue": revenue})
    changed = frame.with_columns(
        pl.when(pl.col("date") == months[-1]).then(10_000).otherwise("revenue").alias("revenue")
    )
    before, after = surprises(noisy(frame)), surprises(noisy(changed))
    assert before.filter(pl.col("month") < months[-1]).equals(after.filter(pl.col("month") < months[-1]))
    assert after["surprise"][-1] > 100


def noisy(frame: pl.DataFrame) -> pl.DataFrame:
    extra = pl.Series(np.random.default_rng(1).integers(0, 9, frame.height))
    return frame.with_columns((pl.col("revenue") + extra).cast(pl.Int64).alias("revenue"))


def test_missing_revenue_month_is_not_treated_as_consecutive() -> None:
    months = pl.date_range(date(2015, 1, 1), date(2019, 6, 1), interval="1mo", eager=True)
    frame = noisy(
        pl.DataFrame({"stock_id": ["2330"] * len(months), "date": months, "revenue": [100] * len(months)})
    )
    gap = date(2018, 6, 1)
    assert gap not in surprises(frame.filter(pl.col("date") != gap))["month"].to_list()


def test_growth_across_the_switch_to_consolidated_revenue_is_not_used() -> None:
    months = pl.date_range(date(2008, 1, 1), date(2017, 1, 1), interval="1mo", eager=True)
    frame = noisy(
        pl.DataFrame({"stock_id": ["2330"] * len(months), "date": months, "revenue": [100] * len(months)})
    )
    usable = surprises(frame)["month"]
    assert usable.filter(usable < date(2013, 6, 1)).max() == date(2013, 1, 1)
    assert usable.filter(usable > date(2013, 1, 1)).min() == date(2016, 2, 1)


def test_holding_return_restores_dividends_and_uses_opening_prices() -> None:
    held = WEEKDAYS.filter(WEEKDAYS.is_between(date(2020, 6, 10), date(2020, 7, 13)))
    bars = price_bars({day: 100.0 if day < date(2020, 7, 1) else 95.0 for day in held})
    dividends = pl.DataFrame(
        {"stock_id": ["2330"], "date": [date(2020, 7, 1)], "before_price": [100.0], "after_price": [95.0]}
    )
    result = holding_returns(bars, CALENDAR, dividend_factors(dividends)).row(0, named=True)
    assert result["return"] == pytest.approx(0.0)
    assert result["corporate_action"] is False


def test_unexplained_jump_is_flagged_and_missing_entry_is_not_filled() -> None:
    held = WEEKDAYS.filter(WEEKDAYS.is_between(date(2020, 6, 11), date(2020, 7, 13)))
    halved = price_bars({day: 100.0 if day < date(2020, 7, 1) else 50.0 for day in held})
    assert holding_returns(halved, CALENDAR, NO_DIVIDEND)["corporate_action"].to_list()[0] is True
    late = halved.filter(pl.col("date") > date(2020, 6, 11))
    assert date(2020, 6, 1) not in holding_returns(late, CALENDAR, NO_DIVIDEND)["month"].to_list()


def test_month_with_an_unrecorded_ex_dividend_date_is_flagged() -> None:
    held = WEEKDAYS.filter(WEEKDAYS.is_between(date(2020, 6, 11), date(2020, 7, 13)))
    bars = price_bars({day: 100.0 if day < date(2020, 7, 1) else 95.0 for day in held})
    unrecorded = bars.with_columns(pl.lit(0.0).alias("change"))
    recorded = pl.DataFrame({"stock_id": ["2330"], "date": [date(2020, 7, 1)], "factor": [100 / 95]})
    assert holding_returns(bars, CALENDAR, NO_DIVIDEND)["corporate_action"].to_list()[0] is False
    assert holding_returns(unrecorded, CALENDAR, NO_DIVIDEND)["corporate_action"].to_list()[0] is True
    assert holding_returns(unrecorded, CALENDAR, recorded)["corporate_action"].to_list()[0] is False


def test_delisted_stock_is_closed_at_its_last_price() -> None:
    held = WEEKDAYS.filter(WEEKDAYS.is_between(date(2020, 6, 11), date(2020, 6, 30)))
    bars = price_bars({day: 100.0 - index for index, day in enumerate(held)})
    result = holding_returns(bars, CALENDAR, NO_DIVIDEND).row(0, named=True)
    assert result["return"] == pytest.approx(-(len(held) - 1) / 100)


def test_liquidity_needs_a_full_window() -> None:
    days = WEEKDAYS[:25]
    bars = pl.DataFrame({"stock_id": ["2330"] * 25, "date": days, "turnover": [60_000_000] * 25})
    assert liquid(bars)["date"].min() == days[19]


def test_spread_is_long_the_best_surprises_and_short_the_worst() -> None:
    scores = np.arange(10.0)
    assert spread_return(scores, scores / 100) == pytest.approx(0.5 * (0.085 - 0.005))


def test_control_separates_real_ranking_from_noise() -> None:
    rng = np.random.default_rng(0)
    months = pl.date_range(date(2005, 2, 1), date(2009, 1, 1), interval="1mo", eager=True)
    table = pl.concat(
        pl.DataFrame(
            {
                "month": [month] * 60,
                "surprise": (scores := rng.normal(size=60)),
                "return": 0.02 * scores + rng.normal(scale=0.05, size=60),
                "corporate_action": [False] * 60,
            }
        )
        for month in months
    )
    noise = table.with_columns(pl.Series("return", rng.normal(scale=0.05, size=table.height)))
    assert evaluate_period(table)["p_value"] < 0.001
    assert evaluate_period(noise)["p_value"] > 0.01


def test_replication_needs_both_periods_to_make_money() -> None:
    whole = {"strategy": {"sharpe": 0.6}, "monthly_mean_double_cost": 0.001, "p_value": 0.04}
    assert all(replication_verdict(whole, [{"monthly_mean": 0.001}, {"monthly_mean": 0.002}]).values())
    uneven = replication_verdict(whole, [{"monthly_mean": -0.001}, {"monthly_mean": 0.005}])
    assert uneven["both_periods_profitable"] is False
    assert uneven["beats_shuffled_signals"] is True
