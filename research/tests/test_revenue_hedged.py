from datetime import date

import polars as pl
import pytest

from futures_research.limit_hits import MIN_SLIPPAGE
from futures_research.revenue_hedged import (
    EXPOSURE,
    INDEX_COST,
    STOCK_FEE,
    STOCK_TAX,
    assess,
    best_names,
    evaluate,
    hedge_returns,
    stock_costs,
    verdict,
    with_trading_costs,
)


def month_rows(month: date, best_return: float, names: int = 20) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "month": [month] * names,
            "stock_id": [f"{number:04d}" for number in range(names)],
            "surprise": [float(number) for number in range(names)],
            "return": [best_return if number >= names * 0.8 else 0.0 for number in range(names)],
            "corporate_action": [False] * names,
            "buy_cost": [0.002] * names,
            "sell_cost": [0.005] * names,
        }
    )


def flat_market(*months: date) -> pl.DataFrame:
    return pl.DataFrame({"month": months, "market": [0.0] * len(months)})


def test_costs_use_the_wider_of_tick_and_minimum_slippage_and_tax_sales_only() -> None:
    table = pl.DataFrame({"month": [date(2020, 1, 1)], "stock_id": ["1101"], "return": [0.1]})
    calendar = pl.DataFrame(
        {"month": [date(2020, 1, 1)], "entry": [date(2020, 1, 13)], "exit": [date(2020, 2, 11)]}
    )
    opens = pl.DataFrame(
        {"stock_id": ["1101"] * 2, "date": [date(2020, 1, 13), date(2020, 2, 11)], "open": [10.0, 99.0]}
    )
    costs = with_trading_costs(table, opens, calendar)
    assert costs["buy_cost"][0] == pytest.approx(STOCK_FEE + 0.05 / 10)
    assert costs["sell_cost"][0] == pytest.approx(STOCK_FEE + 0.1 / 99 + STOCK_TAX)
    assert MIN_SLIPPAGE < 0.1 / 99


def test_hedge_uses_the_nearest_contract_open_on_both_days() -> None:
    calendar = pl.DataFrame(
        {"month": [date(2021, 1, 1)], "entry": [date(2021, 1, 12)], "exit": [date(2021, 2, 18)]}
    )
    bars = pl.DataFrame(
        [
            (date(2021, 1, 12), "202101", 90.0),
            (date(2021, 1, 12), "202102", 95.0),
            (date(2021, 1, 12), "202103", 100.0),
            (date(2021, 2, 18), "202103", 110.0),
            (date(2021, 2, 18), "202104", 120.0),
        ],
        schema=["date", "contract_month", "open"],
        orient="row",
    ).with_columns(pl.lit("position").alias("session"))
    assert hedge_returns(bars, calendar)["market"].to_list() == [pytest.approx(0.1)]


def test_buys_only_the_best_fifth() -> None:
    assert best_names(month_rows(date(2020, 1, 1), 0.1))["stock_id"].to_list() == [
        "0016",
        "0017",
        "0018",
        "0019",
    ]


def test_names_that_stay_are_not_traded_again() -> None:
    basket = best_names(month_rows(date(2020, 1, 1), 0.0))
    assert stock_costs([basket, basket], [0.0, 0.0]).tolist() == pytest.approx(
        [EXPOSURE * 0.002, EXPOSURE * 0.005]
    )


def test_replaced_names_pay_both_sides() -> None:
    first = best_names(month_rows(date(2020, 1, 1), 0.0))
    second = first.with_columns(pl.col("stock_id") + "x")
    assert stock_costs([first, second], [0.0, 0.0]).tolist() == pytest.approx(
        [EXPOSURE * 0.002, EXPOSURE * (0.002 + 0.005 + 0.005)]
    )


def test_hedge_cancels_a_move_shared_with_the_index() -> None:
    months = [date(2020, 1, 1), date(2020, 2, 1)]
    table = pl.concat(
        month_rows(month, 0.0).with_columns(pl.lit(gain).alias("return"))
        for month, gain in zip(months, (0.1, -0.2), strict=True)
    )
    hedge = pl.DataFrame({"month": months, "market": [0.1, -0.2]})
    report = evaluate(table, hedge)
    assert report["without_cost"]["volatility"] == pytest.approx(0.0, abs=1e-12)
    assert report["monthly_cost"] > 2 * EXPOSURE * INDEX_COST


def test_validation_stays_unseen_when_training_fails() -> None:
    months = [date(2010, 1, 1), date(2010, 2, 1), date(2018, 1, 1), date(2018, 2, 1)]
    table = pl.concat(
        month_rows(month, gain) for month, gain in zip(months, (0.0, 0.001, 0.3, 0.2), strict=True)
    )
    report = assess(
        table,
        flat_market(*months),
        (date(2010, 1, 1), date(2010, 12, 1)),
        (date(2018, 1, 1), date(2018, 12, 1)),
        24,
    )
    assert not report["train_passes"]
    assert "validation" not in report


def test_verdict_requires_beating_the_index() -> None:
    report = {
        "strategy": {"sharpe": 1.1, "max_drawdown": 0.1},
        "double_cost": {"sharpe": 0.9},
        "hold": {"sharpe": 1.0, "max_drawdown": 0.2},
        "p_value": 0.0002,
    }
    assert verdict(report, 24) == {
        "beats_holding": False,
        "smaller_drawdown": True,
        "survives_double_cost": False,
        "beats_random_baskets": True,
    }
