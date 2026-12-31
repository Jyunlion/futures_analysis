from datetime import date

import numpy as np
import polars as pl
import pytest

from futures_research.limit_hits import evaluate_period, limit_days, month_end_calendar, sides, spread_return

NO_DIVIDEND = pl.DataFrame(schema={"stock_id": pl.String, "date": pl.Date, "factor": pl.Float64})


def closes(first: date, prices: list[float]) -> pl.DataFrame:
    days = pl.date_range(first, first.replace(day=first.day + len(prices) - 1), eager=True)
    return pl.DataFrame({"stock_id": ["2330"] * len(prices), "date": days, "close": prices})


@pytest.mark.parametrize(
    ("day", "before", "after", "column"),
    [
        (date(2014, 3, 3), 33.3, 35.6, "up"),
        (date(2014, 3, 3), 33.3, 31.0, "down"),
        (date(2016, 3, 1), 33.3, 36.6, "up"),
        (date(2016, 3, 1), 95.5, 105.0, "up"),
        (date(2016, 3, 1), 9.55, 10.5, "up"),
        (date(2016, 3, 1), 1000.0, 900.0, "down"),
    ],
)
def test_limit_close_follows_the_limit_and_tick_of_the_time(
    day: date, before: float, after: float, column: str
) -> None:
    hits = limit_days(closes(day, [before, after]), NO_DIVIDEND)
    assert hits[column].to_list() == [False, True]


def test_close_one_tick_below_the_limit_is_not_a_hit() -> None:
    hits = limit_days(closes(date(2016, 3, 1), [33.3, 36.55]), NO_DIVIDEND)
    assert not hits["up"].any()


def test_dividend_days_and_moves_beyond_the_limit_are_ignored() -> None:
    prices = closes(date(2016, 3, 1), [100.0, 90.0, 130.0])
    dividend = pl.DataFrame({"stock_id": ["2330"], "date": [date(2016, 3, 2)], "factor": [100 / 90]})
    hits = limit_days(prices, dividend)
    assert not hits["up"].any()
    assert not hits["down"].any()


def test_calendar_decides_on_the_last_session_of_the_month() -> None:
    days = pl.date_range(date(2020, 1, 1), date(2020, 4, 30), eager=True)
    first = month_end_calendar(days.filter(days.dt.weekday() <= 5)).row(0, named=True)
    assert first["month"] == date(2020, 1, 1)
    assert first["decided"] == date(2020, 1, 31)
    assert first["entry"] == date(2020, 2, 3)
    assert first["exit"] == date(2020, 3, 2)


def test_sides_short_net_limit_ups_and_buy_only_quiet_stocks() -> None:
    hits = pl.DataFrame(
        {
            "stock_id": ["hot", "hot", "quiet", "quiet", "mixed", "mixed", "weak", "weak"],
            "date": [date(2020, 1, 2), date(2020, 1, 3)] * 4,
            "up": [True, False, False, False, True, False, False, False],
            "down": [False, False, False, False, False, True, True, False],
        }
    )
    assert dict(sides(hits).select("stock_id", "side").iter_rows()) == {
        "hot": -1,
        "quiet": 1,
        "mixed": 0,
        "weak": 0,
    }


def test_spread_ignores_stocks_outside_both_sides() -> None:
    side = np.array([1, 1, -1, 0])
    returns = np.array([0.02, 0.04, -0.01, 9.0])
    assert spread_return(side, returns) == pytest.approx(0.5 * (0.03 + 0.01))


def month_table(rng: np.random.Generator, effect: float, shorts: int) -> pl.DataFrame:
    side = np.array([-1] * shorts + [1] * 40)
    return pl.concat(
        pl.DataFrame(
            {
                "month": [month] * len(side),
                "side": side,
                "return": effect * side + rng.normal(scale=0.05, size=len(side)),
                "corporate_action": [False] * len(side),
            }
        )
        for month in pl.date_range(date(2005, 2, 1), date(2009, 1, 1), interval="1mo", eager=True)
    )


def test_control_separates_a_real_effect_from_noise() -> None:
    rng = np.random.default_rng(0)
    assert evaluate_period(month_table(rng, 0.02, 10))["p_value"] < 0.001
    assert evaluate_period(month_table(rng, 0.0, 10))["p_value"] > 0.01


def test_months_with_too_few_names_stay_flat_and_free() -> None:
    table = month_table(np.random.default_rng(0), 0.02, 10)
    thin = table.filter((pl.col("month") > date(2005, 6, 1)) | (pl.col("side") > 0))
    report = evaluate_period(thin)
    assert report["months"] - report["months_traded"] == 5
    full = evaluate_period(table.filter(pl.col("month") > date(2005, 6, 1)))
    assert report["monthly_mean"] * report["months"] == pytest.approx(full["monthly_mean"] * full["months"])
