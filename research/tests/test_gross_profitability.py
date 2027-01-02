from datetime import date

import numpy as np
import polars as pl
import pytest

from futures_research.gross_profitability import (
    PLACEBOS,
    monthly_profitability,
    quarterly_profitability,
    survivorship_checks,
    swapped_between_companies,
    with_profitability_score,
)

ENDS = ((3, 31), (6, 30), (9, 30), (12, 31))


def quarter_ends(first: int, last: int) -> list[date]:
    return [date(year, month, day) for year in range(first, last + 1) for month, day in ENDS]


def statement(stock: str, name: str, values: dict[date, float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": list(values),
            "stock_id": [stock] * len(values),
            "type": [name] * len(values),
            "value": [float(value) for value in values.values()],
        }
    )


def measured(stock: str, profits: dict[date, float], assets: dict[date, float]) -> pl.DataFrame:
    return quarterly_profitability(
        statement(stock, "GrossProfit", profits), statement(stock, "TotalAssets", assets)
    )


def test_four_quarters_of_profit_are_divided_by_assets_a_year_earlier() -> None:
    days = quarter_ends(2008, 2009)
    quarters = measured(
        "1101",
        {day: index for index, day in enumerate(days)},
        {day: 100 + index for index, day in enumerate(days)},
    )
    last = quarters.filter(pl.col("quarter") == date(2009, 12, 31))
    assert last["profitability"].to_list() == pytest.approx([(4 + 5 + 6 + 7) / 103])


def test_quarters_become_known_after_the_latest_legal_deadline() -> None:
    days = quarter_ends(2008, 2009)
    quarters = measured("1101", dict.fromkeys(days, 1), dict.fromkeys(days, 10))
    known = dict(quarters.select("quarter", "known").rows())
    assert known[date(2009, 3, 31)] == date(2009, 5, 15)
    assert known[date(2009, 6, 30)] == date(2009, 9, 15)
    assert known[date(2009, 9, 30)] == date(2009, 11, 15)
    assert known[date(2009, 12, 31)] == date(2010, 4, 30)


def test_a_missing_quarter_gives_no_value() -> None:
    days = quarter_ends(2008, 2009)
    profits = {day: 1.0 for day in days if day != date(2009, 6, 30)}
    found = measured("1101", profits, dict.fromkeys(days, 10))["quarter"].to_list()
    assert found == [date(2009, 3, 31)]


def test_parent_only_and_consolidated_reports_are_never_mixed() -> None:
    days = quarter_ends(2011, 2014)
    found = measured("1101", dict.fromkeys(days, 1), dict.fromkeys(days, 10))["quarter"].to_list()
    assert found == [*quarter_ends(2012, 2012), date(2013, 12, 31), *quarter_ends(2014, 2014)]


def test_financial_companies_have_no_value() -> None:
    days = quarter_ends(2008, 2009)
    assert measured("2882", dict.fromkeys(days, 1), dict.fromkeys(days, 10)).is_empty()


def test_decision_uses_the_newest_known_quarter_and_drops_stale_ones() -> None:
    quarters = pl.DataFrame(
        {
            "stock_id": ["a", "a", "old"],
            "quarter": [date(2009, 9, 30), date(2009, 12, 31), date(2008, 12, 31)],
            "known": [date(2009, 11, 15), date(2010, 4, 30), date(2009, 4, 30)],
            "profitability": [0.1, 0.2, 0.3],
        }
    )
    calendar = pl.DataFrame(
        {"month": [date(2010, 4, 1), date(2010, 5, 1)], "decided": [date(2010, 4, 12), date(2010, 5, 10)]}
    )
    assert monthly_profitability(quarters, calendar).rows() == [
        (date(2010, 4, 1), "a", 0.1),
        (date(2010, 4, 1), "old", 0.3),
        (date(2010, 5, 1), "a", 0.2),
    ]


def test_stocks_without_statements_keep_a_middle_rank() -> None:
    month = date(2010, 5, 1)
    names = {"month": [month] * 3, "stock_id": ["a", "b", "gone"]}
    scored = with_profitability_score(
        pl.DataFrame({**names, "surprise": [1.0, 2.0, 3.0]}),
        pl.DataFrame({"month": [month] * 2, "stock_id": ["a", "b"], "profitability": [0.3, 0.1]}),
        pl.DataFrame({**names, "volatility": [0.3, 0.2, 0.1]}),
    )
    assert scored["profit_rank"].to_list() == pytest.approx([1.0, 0.5, 0.5])
    assert scored["three_way"].to_list() == pytest.approx([5 / 9, (4 / 3 + 0.5) / 3, 2.5 / 3])


def test_placebo_moves_whole_histories_and_keeps_who_has_statements() -> None:
    months = [date(2010, 5, 1), date(2010, 6, 1)]
    real = pl.DataFrame(
        {
            "month": [*months, *months, months[1]],
            "stock_id": ["a", "a", "b", "b", "c"],
            "profitability": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )
    for seed in range(5):
        swapped = swapped_between_companies(real, np.random.default_rng(seed))
        keys = ["month", "stock_id"]
        assert swapped.select(keys).equals(real.sort(keys).select(keys))
        assert set(swapped["profitability"].to_list()) <= set(real["profitability"].to_list())


def test_survivorship_checks_need_real_profitability_to_win() -> None:
    real = pl.DataFrame({"month": [date(2010, 5, 1)], "stock_id": ["a"], "profitability": [0.1]})

    def sharpe_of(values: pl.DataFrame, missing_rank: float = 0.5) -> float:
        return 0.7

    good = survivorship_checks(0.9, 0.6, sharpe_of, real)
    assert good["beats_placebos"] and good["survives_worst_case"]
    assert good["placebo_p_value"] == pytest.approx(1 / (1 + PLACEBOS))
    bad = survivorship_checks(0.7, 0.8, sharpe_of, real)
    assert not bad["beats_placebos"] and not bad["survives_worst_case"]
