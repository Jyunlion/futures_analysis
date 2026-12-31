from datetime import date

import polars as pl
import pytest

from futures_research.revenue_low_turnover import (
    assess,
    buffered_baskets,
    buffered_names,
    edge,
    fund_returns,
    with_measured_return,
)

NAMES = [f"{number:04d}" for number in range(20)]


def month_rows(month: date, surprises: list[float], gain: float = 0.0) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "month": [month] * 20,
            "stock_id": NAMES,
            "surprise": surprises,
            "return": [gain] * 20,
            "corporate_action": [False] * 20,
            "buy_cost": [0.002] * 20,
            "sell_cost": [0.005] * 20,
        }
    )


RISING = [float(number) for number in range(20)]


def test_first_month_buys_the_best_fifth() -> None:
    assert buffered_names(month_rows(date(2010, 1, 1), RISING), set())["stock_id"].to_list() == NAMES[16:]


def test_holding_stays_while_in_the_best_two_fifths_and_the_best_new_name_fills_the_gap() -> None:
    chosen = buffered_names(month_rows(date(2010, 1, 1), RISING), {"0012", "0013", "0014", "0011"})
    assert chosen["stock_id"].to_list() == ["0012", "0013", "0014", "0019"]


def test_basket_size_never_exceeds_a_fifth() -> None:
    assert buffered_names(month_rows(date(2010, 1, 1), RISING), set(NAMES)).height == 4


def test_corporate_action_does_not_change_selection_and_takes_the_average_of_the_rest() -> None:
    rows = month_rows(date(2010, 1, 1), RISING).with_columns(
        pl.when(pl.col("stock_id") == "0019").then(9.0).otherwise(0.1).alias("return"),
        (pl.col("stock_id") == "0019").alias("corporate_action"),
    )
    basket = buffered_baskets([rows])[0]
    assert "0019" in basket["stock_id"]
    assert basket["return"].to_list() == pytest.approx([0.1] * 4)
    assert with_measured_return(rows)["return"].max() == pytest.approx(0.1)


def test_fund_return_covers_the_same_days_as_the_basket() -> None:
    calendar = pl.DataFrame(
        {"month": [date(2020, 1, 1)], "entry": [date(2020, 1, 13)], "exit": [date(2020, 2, 11)]}
    )
    index = pl.DataFrame({"date": [date(2020, 1, 13), date(2020, 2, 11)], "index": [2.0, 2.2]})
    assert fund_returns(index, calendar)["fund"].to_list() == [pytest.approx(0.1)]


def test_edge_needs_margin_over_holding() -> None:
    report = {
        "strategy": {"sharpe": 0.5},
        "double_cost": {"sharpe": 0.45},
        "hold": {"sharpe": 0.4},
        "fund": {"sharpe": 0.45},
        "p_value": 0.01,
    }
    assert edge(report, 0.05) == {
        "beats_holding": False,
        "beats_fund": True,
        "survives_double_cost": True,
        "beats_random_baskets": True,
    }


def test_validation_stays_unseen_without_a_training_edge() -> None:
    months = [date(2010, 1, 1), date(2010, 2, 1), date(2018, 1, 1), date(2018, 2, 1)]
    table = pl.concat(
        month_rows(month, RISING, gain) for month, gain in zip(months, (-0.1, -0.2, 0.3, 0.2), strict=True)
    )
    benchmarks = pl.DataFrame({"month": months, "market": [0.01, 0.02] * 2, "fund": [0.01, 0.02] * 2})
    report = assess(
        table,
        benchmarks,
        (date(2010, 1, 1), date(2010, 12, 1)),
        (date(2018, 1, 1), date(2018, 12, 1)),
        25,
    )
    assert "validation" not in report
