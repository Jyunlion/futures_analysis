from datetime import date, timedelta

import polars as pl
import pytest

from futures_research.backtest import Backtester, continuous_close, gold_roll_day
from futures_research.gold_trend import in_local_currency, splice, train_verdict, trend_votes, yearly_returns

START = date(2008, 1, 1)


def days(count: int) -> list[date]:
    return [START + timedelta(days=i) for i in range(count)]


def test_votes_average_the_three_horizons_and_wait_for_the_longest() -> None:
    rising_then_dipping = [100.0 + i for i in range(290)] + [360.0] * 10
    votes = trend_votes(pl.DataFrame({"date": days(300), "continuous": rising_then_dipping}))["target"]
    assert votes[251] == 0.0
    assert votes[252] == 1.0
    assert votes[290] == pytest.approx(1 / 3)


def test_votes_do_not_change_when_later_prices_change() -> None:
    prices = [100.0 + (i * 7) % 13 for i in range(320)]
    changed = [*prices[:300], *[1.0] * 20]
    first, second = (
        trend_votes(pl.DataFrame({"date": days(320), "continuous": p}))["target"].to_list()
        for p in (prices, changed)
    )
    assert first[:300] == second[:300]


def test_dollar_returns_include_the_currency_move() -> None:
    dollar = pl.DataFrame({"date": days(2), "return": [0.0, 0.1]})
    rates = pl.DataFrame({"date": days(2), "rate": [30.0, 33.0]})
    assert in_local_currency(dollar, rates)["return"].to_list() == pytest.approx([0.0, 0.21])


def test_splice_switches_to_the_traded_contract_after_its_first_day() -> None:
    before = pl.DataFrame({"date": days(4), "return": [0.1] * 4})
    after = pl.DataFrame({"date": days(4)[2:], "return": [0.0, 0.5]})
    joined = splice(before, after)
    assert joined["return"].to_list() == [0.1, 0.1, 0.1, 0.5]
    assert joined["continuous"][-1] == pytest.approx(1.1**3 * 1.5)


def gold_bars() -> pl.DataFrame:
    rows = [
        (date(2008, 4, day), month, "position", *[price] * 5, 100)
        for day in (11, 14, 15)
        for month, price in (("200804", 3000.0), ("200806", 3010.0))
    ]
    names = ["date", "contract_month", "session", "open", "high", "low", "close", "settlement", "volume"]
    return pl.DataFrame(rows, schema=names, orient="row")


def test_gold_series_and_core_roll_on_the_same_day() -> None:
    bars = gold_bars()
    series = continuous_close(bars, roll_day=gold_roll_day())
    assert series["contract_month"].to_list() == ["200804", "200804", "200806"]
    targets = series.select("date", pl.lit(1.0).alias("target"))
    daily = Backtester(bars).run(targets, bars["date"][0], bars["date"][-1], market="gold").daily
    assert daily["contract"].to_list() == [0, 200804, 200806]


def test_yearly_returns_compound_within_each_year() -> None:
    daily = pl.DataFrame({"date": [date(2008, 12, 30), date(2009, 1, 5)], "equity": [1_100_000.0, 990_000.0]})
    assert yearly_returns(daily) == pytest.approx({2008: 0.1, 2009: -0.1})


def test_one_lucky_year_is_not_enough() -> None:
    strategy = {"sharpe": 0.6, "sharpe_double_cost": 0.5, "max_drawdown": 0.2}
    report = {
        "strategy": strategy,
        "hold": {"sharpe": 0.5},
        "control": {"p_value": 0.05},
        "years": {2008: 0.9, 2009: -0.1, 2010: 0.05},
    }
    verdict = train_verdict(report)
    assert not verdict.pop("positive_without_best_year")
    assert all(verdict.values())
