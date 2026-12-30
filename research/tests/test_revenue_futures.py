from datetime import date

import polars as pl
import pytest

from futures_research.revenue_futures import (
    FEE_AND_TAX,
    contract_returns,
    index_returns,
    one_way_cost,
    roll_calendar,
    tradable,
    verdict,
)

DAYS = pl.date_range(date(2020, 1, 1), date(2020, 6, 30), eager=True)
SESSIONS = DAYS.filter(DAYS.dt.weekday() <= 5).to_list()
EXPIRY = {
    "202001": date(2020, 1, 15),
    "202002": date(2020, 2, 19),
    "202003": date(2020, 3, 18),
    "202004": date(2020, 4, 15),
}
NO_FACTOR = pl.DataFrame(schema={"stock_id": pl.String, "date": pl.Date, "factor": pl.Float64})


def contract_bars(futures_id: str = "CDF", volume: int = 500) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "futures_id": futures_id,
                "stock_id": "2330",
                "contract_month": month,
                "session": "position",
                "date": day,
                "open": 100.0,
                "settlement": 100.0,
                "volume": volume,
            }
            for month, last in EXPIRY.items()
            for day in SESSIONS
            if day <= last
        ]
        + [
            {
                "futures_id": futures_id,
                "stock_id": "2330",
                "contract_month": "202005",
                "session": "position",
                "date": day,
                "open": 100.0,
                "settlement": 100.0,
                "volume": volume,
            }
            for day in SESSIONS
            if day <= date(2020, 5, 20)
        ]
    )


BARS = contract_bars()
CALENDAR = roll_calendar(BARS)


def test_roll_is_decided_two_sessions_before_expiry_and_filled_the_next_day() -> None:
    row = CALENDAR.filter(pl.col("contract") == "202003").row(0, named=True)
    assert row["decided"] == date(2020, 2, 17)
    assert row["entry"] == date(2020, 2, 18)
    assert row["exit"] == date(2020, 3, 17)
    assert row["month"] == date(2020, 2, 1)


def test_revenue_not_yet_due_is_replaced_by_the_previous_month() -> None:
    early = BARS.filter(~((pl.col("contract_month") == "202002") & (pl.col("date") > date(2020, 2, 7))))
    row = roll_calendar(early).filter(pl.col("contract") == "202003").row(0, named=True)
    assert row["decided"] == date(2020, 2, 5)
    assert row["month"] == date(2020, 1, 1)


def test_each_stock_uses_only_its_most_traded_contract() -> None:
    bars = pl.concat([BARS, contract_bars("QFF", 900), contract_bars("XXF", 50)])
    chosen = tradable(bars, CALENDAR)
    assert chosen["futures_id"].unique().to_list() == ["QFF"]
    assert tradable(contract_bars("XXF", 50), CALENDAR).is_empty()


def test_cost_is_at_least_one_tick() -> None:
    costs = pl.DataFrame({"price": [100.0, 99.0]}).select(one_way_cost(pl.col("price")).alias("cost"))["cost"]
    assert costs[0] == pytest.approx(0.005 + FEE_AND_TAX)
    assert costs[1] == pytest.approx(0.1 / 99 + FEE_AND_TAX)


def test_return_restores_dividends_and_falls_back_to_settlement_without_an_exit_trade() -> None:
    ex_date, leaving = date(2020, 3, 2), date(2020, 3, 17)
    fallen = pl.when(pl.col("date") >= ex_date).then(95.0).otherwise(100.0)
    bars = BARS.with_columns(fallen.alias("settlement")).with_columns(
        pl.when(pl.col("date") == leaving).then(0.0).otherwise(fallen).alias("open")
    )
    factors = pl.DataFrame({"stock_id": ["2330"], "date": [ex_date], "factor": [100 / 95]})
    row = contract_returns(bars, CALENDAR, factors).filter(pl.col("contract") == "202003").row(0, named=True)
    assert row["return"] == pytest.approx(0.0)
    assert row["corporate_action"] is False


def test_unexplained_jump_is_flagged() -> None:
    halved = BARS.with_columns(
        pl.when(pl.col("date") >= date(2020, 3, 2)).then(50.0).otherwise(100.0).alias("settlement")
    )
    flagged = contract_returns(halved, CALENDAR, NO_FACTOR).filter(pl.col("contract") == "202003")
    assert flagged["corporate_action"].to_list() == [True]


def test_index_benchmark_pays_costs_on_both_sides() -> None:
    market = index_returns(BARS, CALENDAR)["market"]
    assert market[0] == pytest.approx(-(2 / 100 + 0.00008))


def test_verdict_compares_with_holding_the_index() -> None:
    report = {
        "strategy": {"sharpe": 1.2, "max_drawdown": 0.1},
        "double_cost": {"sharpe": 0.9},
        "hold": {"sharpe": 1.0, "max_drawdown": 0.3},
        "p_value": 0.001,
    }
    assert verdict(report, 23) == {
        "beats_holding": True,
        "smaller_drawdown": True,
        "survives_double_cost": False,
        "beats_shuffled_signals": True,
    }
