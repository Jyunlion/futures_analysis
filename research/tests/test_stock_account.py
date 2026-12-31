from datetime import date

import polars as pl
import pytest

from futures_research.stock_account import account_bars, account_baskets, account_growth, run_account

DAYS = [date(2010, 5, day) for day in (10, 11, 12, 13)]


def prices(closes: list[float], opens: list[float], changes: list[float]) -> pl.DataFrame:
    count = len(closes)
    return pl.DataFrame(
        {
            "stock_id": ["1101"] * count,
            "date": DAYS[:count],
            "open": opens,
            "close": closes,
            "change": changes,
            "volume": [1000] * count,
        }
    )


NO_FACTORS = pl.DataFrame(schema={"stock_id": pl.String, "date": pl.Date, "factor": pl.Float64})


def test_ex_dividend_drop_becomes_cash_and_is_not_a_share_change() -> None:
    factors = pl.DataFrame({"stock_id": ["1101"], "date": [DAYS[1]], "factor": [100 / 80]})
    bars = account_bars(prices([100.0, 80.0], [100.0, 80.0], [0.0, 0.0]), factors)
    assert bars["cash_dividend"].to_list() == pytest.approx([0.0, 20.0])
    assert bars["share_ratio"].to_list() == [1.0, 1.0]


def test_unrecorded_share_change_scales_shares_at_the_open() -> None:
    jump = account_bars(prices([10.0, 20.5], [10.0, 20.0], [0.0, 0.5]), NO_FACTORS)
    unknown = account_bars(prices([10.0, 9.5], [10.0, 9.4], [0.0, 0.0]), NO_FACTORS)
    assert jump["share_ratio"].to_list() == pytest.approx([1.0, 0.5])
    assert unknown["share_ratio"].to_list() == pytest.approx([1.0, 10.0 / 9.4])


def test_baskets_are_decided_before_entry_and_closed_at_the_last_exit() -> None:
    calendar = pl.DataFrame(
        {
            "month": [date(2010, 5, 1), date(2010, 6, 1)],
            "decided": [DAYS[0], DAYS[2]],
            "entry": [DAYS[1], DAYS[3]],
            "exit": [DAYS[3], date(2010, 7, 1)],
        }
    )
    baskets = account_baskets({date(2010, 5, 1): ["1101"]}, calendar)
    assert baskets.rows() == [(DAYS[0], ["1101"]), (DAYS[2], [])]


def test_account_trades_through_the_rust_core() -> None:
    bars = account_bars(prices([40.0, 40.0, 41.0, 41.0], [40.0] * 3 + [41.0], [0.0] * 4), NO_FACTORS)
    bars = bars.with_columns(pl.lit(1.0).alias("share_ratio"))
    baskets = pl.DataFrame({"date": [DAYS[0], DAYS[2]], "stocks": [["1101"], []]})
    result = run_account(bars, baskets, max_drawdown=1.0)
    assert result.events["kind"].to_list() == ["buy", "sell"]
    assert result.events["shares"].to_list() == [20_000, -20_000]
    growth = account_growth(result, DAYS[1], DAYS[3])["growth"]
    gain = 20_000 - result.events["cost"].sum()
    assert (1 + growth).product() - 1 == pytest.approx(gain / 1_000_000)
