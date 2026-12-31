import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from futures_research.backtest import Backtester, continuous_close, expiry, performance
from futures_research.baselines import crash_scenario, hold, trend
from futures_research.confirmation import screen
from futures_research.dataset import (
    ContractError,
    check_contract,
    load,
    load_partitions,
    repair_ranges,
    split_bounds,
)
from futures_research.options import index_neutral_return, leg_cost, put_spreads
from futures_research.outcomes import block_bootstrap, simulate
from futures_research.paths import CONTRACTS
from futures_research.signals import (
    average_of,
    basis_discount,
    depositary_premium,
    equal_weight,
    expected_dividend_yield,
    foreign_position,
    foreign_spot_buying,
    margin_deleveraging,
    month_turn,
    panic_rebound,
    put_call_open_interest,
    retail_positioning,
    revenue_acceleration,
    strong_currency,
    us_semiconductor_momentum,
    volatility_target,
    winter_half,
)
from futures_research.stock_futures import front_month, quoted_half_spread, tradable_by_month

COLUMNS = ["date", "contract_month", "session", "open", "high", "low", "close", "settlement", "volume"]


def bar(day: date, month: str, price: float) -> tuple[object, ...]:
    return (day, month, "position", price, price, price, price, price, 100)


def frame(rows: list[tuple[object, ...]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=COLUMNS, orient="row")


def futures_row(day: str) -> dict[str, object]:
    return {
        "date": day,
        "futures_id": "TX",
        "contract_month": "202201",
        "session": "position",
        "open": 1.0,
        "high": 1.0,
        "low": 1.0,
        "close": 1.0,
        "volume": 1,
        "settlement": 1.0,
        "open_interest": 1,
    }


def test_contract_rejects_duplicates_and_wrong_types() -> None:
    good = pl.DataFrame([futures_row("2021-12-30")])
    assert check_contract(good, "futures_daily")["date"][0] == date(2021, 12, 30)
    with pytest.raises(ContractError, match="duplicate"):
        check_contract(pl.concat([good, good]), "futures_daily")
    with pytest.raises(ContractError, match="schema"):
        check_contract(good.with_columns(pl.col("open").cast(pl.Int64)), "futures_daily")


def test_final_test_period_is_hidden(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    pl.DataFrame([futures_row("2021-12-30"), futures_row("2022-01-03")]).write_parquet(tmp_path / "x.parquet")
    monkeypatch.delenv("UNLOCK_FINAL_TEST", raising=False)
    assert load("x", "futures_daily", tmp_path)["date"].to_list() == [date(2021, 12, 30)]
    monkeypatch.setenv("UNLOCK_FINAL_TEST", "yes")
    assert load("x", "futures_daily", tmp_path).height == 2


def test_splits_do_not_overlap() -> None:
    assert split_bounds("train")[1] < split_bounds("validation")[0]
    assert split_bounds("validation")[1] < split_bounds("final_test")[0]


def test_every_contract_states_time_zone_and_availability() -> None:
    for path in CONTRACTS.glob("*.json"):
        contract = json.loads(path.read_text())
        assert contract["timezone"] and contract["available"] and contract["key"]


def test_missing_range_is_repaired_from_open_and_close() -> None:
    broken = frame([(date(2024, 1, 2), "202402", "position", 100.0, 0.0, 0.0, 98.0, 98.0, 3)])
    assert repair_ranges(broken).select("high", "low").row(0) == (100.0, 98.0)


def test_continuous_series_ignores_the_roll_gap() -> None:
    days = [date(2024, 1, 11), date(2024, 1, 12), date(2024, 1, 15), date(2024, 1, 16)]
    bars = frame([bar(d, "202401", 100.0) for d in days] + [bar(d, "202402", 90.0) for d in days])
    series = continuous_close(bars)
    assert series["contract_month"].to_list() == ["202401", "202401", "202402", "202402"]
    assert series["continuous"].to_list() == [1.0, 1.0, 1.0, 1.0]


def test_expiry_is_the_third_wednesday_from_the_core() -> None:
    months = pl.DataFrame({"contract_month": ["201705", "202401", "202504"]})
    assert months.select(expiry()).to_series().to_list() == [
        date(2017, 5, 17),
        date(2024, 1, 17),
        date(2025, 4, 16),
    ]


def test_future_prices_do_not_change_past_signals() -> None:
    days = pl.date_range(date(2020, 1, 1), date(2021, 6, 1), eager=True)
    prices = np.exp(np.random.default_rng(1).normal(0, 0.01, len(days)).cumsum())
    series = pl.DataFrame({"date": days, "continuous": prices})
    changed = series.with_columns(
        pl.when(pl.int_range(pl.len()) >= 400).then(9.0).otherwise("continuous").alias("continuous")
    )
    assert trend(series, 1.0)[:400].equals(trend(changed, 1.0)[:400])


def test_python_binding_runs_the_core() -> None:
    days = [date(2024, 1, 2), date(2024, 1, 3)]
    bars = frame([bar(days[0], "202402", 10_000.0), bar(days[1], "202402", 10_000.0)])
    result = Backtester(bars).run(hold(bars, 1.0), days[0], days[1])
    assert result.events["kind"].to_list() == ["trade"]
    assert result.daily["units"].to_list() == [0, 10]
    with pytest.raises(ValueError, match="unknown field"):
        Backtester(bars).run(hold(bars, 1.0), days[0], days[1], typo=1)


def test_locked_crash_loses_more_than_the_stop_line_when_leveraged() -> None:
    assert crash_scenario(1.0) == pytest.approx(-0.228, abs=0.002)
    assert crash_scenario(2.0) < -0.5


def test_simulation_stops_at_the_drawdown_limit() -> None:
    falling = simulate(np.full((1, 247), -0.01))
    assert falling["p_stop"] == 1.0
    assert falling["median"] == pytest.approx(0.65, abs=0.01)


def test_goal_is_an_annual_rate_over_the_whole_horizon() -> None:
    twelve_percent = 1.12 ** (1 / 247) - 1
    sixteen_percent = 1.16 ** (1 / 247) - 1
    for days in (247, 5 * 247):
        assert simulate(np.full((1, days), twelve_percent))["p_goal"] == 0.0
        assert simulate(np.full((1, days), sixteen_percent))["p_goal"] == 1.0


def test_goal_does_not_count_once_the_stop_was_hit() -> None:
    crash = np.concatenate([np.full((1, 200), 0.01), np.full((1, 47), -0.01)], axis=1)
    outcome = simulate(crash)
    assert (outcome["p_stop"], outcome["p_goal"], outcome["p_loss"]) == (1.0, 0.0, 0.0)


def test_bootstrap_is_reproducible_and_keeps_blocks() -> None:
    values = np.arange(1000.0)
    sample = block_bootstrap(values, samples=50)
    assert np.array_equal(sample, block_bootstrap(values, samples=50))
    assert block_bootstrap(values, samples=3, years=5).shape == (3, 5 * 247)
    assert (np.diff(sample, axis=1) == 1).mean() > 0.9


def test_performance_of_flat_equity() -> None:
    assert performance(np.full(10, 1_000_000.0))["sharpe"] == 0.0


def test_volatility_target_halves_exposure_when_volatility_doubles() -> None:
    days = pl.date_range(date(2020, 1, 1), date(2020, 3, 20), eager=True)
    swing = [0.02 * (-1) ** i if i < 40 else 0.04 * (-1) ** i for i in range(len(days))]
    target = volatility_target(pl.DataFrame({"date": days, "return": swing}))["target"]
    assert target[18] == 0.0
    assert target[39] / target[-1] == pytest.approx(2.0)
    calm = volatility_target(pl.DataFrame({"date": days, "return": [x / 100 for x in swing]}))["target"]
    assert calm[-1] == 2.0


def test_foreign_position_follows_net_open_interest() -> None:
    days = pl.date_range(date(2020, 1, 1), date(2020, 3, 31), eager=True)
    n = len(days)
    rising = pl.DataFrame(
        {
            "date": days,
            "investor": ["外資"] * n,
            "long_open_interest": list(range(n)),
            "short_open_interest": [0] * n,
        }
    )
    series = pl.DataFrame({"date": days})
    target = foreign_position(series, rising)["target"]
    assert target[58] == 0.0
    assert target[59:].to_list() == [1.0] * (n - 59)
    falling = rising.with_columns((-pl.col("long_open_interest")).alias("long_open_interest"))
    assert foreign_position(series, falling)["target"].sum() == 0.0


def test_retail_positioning_counts_weekly_contracts_and_ignores_spreads() -> None:
    days = pl.date_range(date(2020, 1, 1), date(2020, 3, 31), eager=True)
    n = len(days)
    institutions = pl.DataFrame(
        {
            "date": [*days, *days],
            "investor": ["外資"] * n + ["自營商"] * n,
            "long_open_interest": [0] * (2 * n - 1) + [10],
            "short_open_interest": [16] * n + [0] * n,
        }
    )
    contracts = pl.concat(
        pl.DataFrame(
            {
                "date": days,
                "contract_month": [month] * n,
                "session": ["position"] * n,
                "open_interest": [held] * (n - 2) + [later, held],
            }
        )
        for month, held, later in (("202001", 64, 64), ("202001W1", 64, 192), ("202001/202002", 9, 900))
    )
    target = retail_positioning(pl.DataFrame({"date": days}), institutions, contracts)["target"]
    assert target[:-2].sum() == 0.0
    assert target[-2:].to_list() == [1.0, 1.0]


def test_basis_discount_is_long_only_when_futures_get_cheaper() -> None:
    days = pl.date_range(date(2020, 1, 1), date(2020, 3, 31), eager=True)
    marks = [100.0] * (len(days) - 5) + [98.0] * 5
    series = pl.DataFrame({"date": days, "mark": marks})
    spot = pl.DataFrame({"date": days, "close": [100.0] * len(days)})
    target = basis_discount(series, spot)["target"]
    assert target[-6] == 0.0
    assert target[-1] == 1.0


def test_us_signal_uses_only_sessions_dated_up_to_the_decision_day() -> None:
    us_days = pl.date_range(date(2020, 1, 1), date(2020, 1, 10), eager=True)
    closes = [100.0] * 9 + [200.0]
    index = pl.DataFrame({"date": us_days, "close": closes})
    series = pl.DataFrame({"date": [date(2020, 1, 9), date(2020, 1, 10), date(2020, 1, 12)]})
    assert us_semiconductor_momentum(series, index)["target"].to_list() == [0.0, 1.0, 1.0]


def test_average_of_signals_gives_partial_exposure() -> None:
    days = [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)]
    first = pl.DataFrame({"date": days, "target": [1.0, 1.0, 0.0]})
    second = pl.DataFrame({"date": days, "target": [1.0, 0.0, 0.0]})
    assert average_of(first, second)["target"].to_list() == [1.0, 0.5, 0.0]


def test_flow_signals_wait_for_a_full_month_of_data() -> None:
    days = pl.date_range(date(2020, 1, 1), date(2020, 1, 31), eager=True)
    series = pl.DataFrame({"date": days})
    n = len(days)
    flows = pl.DataFrame(
        {"date": days, "investor": ["Foreign_Investor"] * n, "buy": [2] * n, "sell": [1] * n}
    )
    assert foreign_spot_buying(series, flows)["target"].to_list() == [0.0] * 19 + [1.0] * (n - 19)
    balances = pl.DataFrame({"date": days, "item": ["MarginPurchase"] * n, "balance": list(range(n, 0, -1))})
    assert margin_deleveraging(series, balances)["target"].to_list() == [0.0] * 20 + [1.0] * (n - 20)


def test_screen_detects_a_real_signal_and_rejects_noise() -> None:
    rng = np.random.default_rng(3)
    n = 1500
    days = [date.fromordinal(733_000 + i) for i in range(n)]
    target = rng.integers(0, 2, n).astype(float)
    later = 0.004 * (target - 0.5) + rng.normal(0, 0.01, n)
    series = pl.DataFrame({"date": days, "return": np.concatenate([[0.0, 0.0], later[:-2]])})
    assert screen(series, pl.DataFrame({"date": days, "target": target}))["p_value"] < 0.01
    noise = pl.DataFrame({"date": days, "target": rng.integers(0, 2, n).astype(float)})
    assert screen(series, noise)["p_value"] > 0.05


def test_month_turn_decides_one_day_ahead() -> None:
    days = pl.date_range(date(2020, 1, 28), date(2020, 2, 7), eager=True)
    target = month_turn(pl.DataFrame({"date": days}))
    held = target.filter(pl.col("target") == 1.0)["date"].to_list()
    decisions = [date(2020, 1, 30), date(2020, 1, 31), date(2020, 2, 1), date(2020, 2, 2)]
    assert [day for day in held if day >= date(2020, 1, 30) and day < date(2020, 2, 6)] == decisions


def test_put_call_open_interest_follows_the_ratio_not_the_price() -> None:
    days = pl.date_range(date(2020, 1, 1), date(2020, 3, 31), eager=True)
    puts = [100] * (len(days) - 1) + [150]
    totals = pl.DataFrame({"date": days, "put_open_interest": puts, "call_open_interest": [100] * len(days)})
    target = put_call_open_interest(pl.DataFrame({"date": days}), totals)["target"]
    assert target[-1] == 1.0
    assert target[:-1].sum() == 0.0


def test_panic_rebound_invests_only_after_volatility_jumps() -> None:
    days = pl.date_range(date(2020, 1, 1), date(2021, 3, 31), eager=True)
    calm = [0.001 * (-1) ** index for index in range(len(days))]
    returns = [*calm[:-5], -0.05, 0.05, -0.05, 0.05, -0.05]
    target = panic_rebound(pl.DataFrame({"date": days, "return": returns}))["target"]
    assert target[-4:].to_list() == [1.0] * 4
    assert target[:271].sum() == 0.0


def test_strong_currency_needs_fewer_twd_per_dollar_and_skips_missing_quotes() -> None:
    days = pl.date_range(date(2020, 1, 1), date(2020, 1, 25), eager=True)
    price = [32.0] * 22 + [0.0, 31.0, 33.0]
    quotes = pl.DataFrame({"date": days, "spot_buy": price, "spot_sell": price})
    target = strong_currency(pl.DataFrame({"date": days}), quotes)["target"]
    assert target[-4:].to_list() == [0.0, 0.0, 1.0, 0.0]


def test_revenue_is_unknown_before_the_legal_deadline() -> None:
    months = pl.date_range(date(2018, 1, 1), date(2020, 1, 1), "1mo", eager=True)
    revenue = pl.DataFrame({"date": months, "revenue": [100] * (len(months) - 1) + [200]})
    days = pl.date_range(date(2020, 1, 8), date(2020, 1, 11), eager=True)
    target = revenue_acceleration(pl.DataFrame({"date": days}), revenue)["target"]
    assert target.to_list() == [0.0, 0.0, 1.0, 1.0]


def test_equal_weight_waits_for_half_of_the_signals() -> None:
    days = [date(2020, 1, day) for day in (1, 2, 3, 4)]
    early = pl.DataFrame({"date": days, "target": [1.0, 1.0, 0.0, 1.0]})
    late = pl.DataFrame({"date": days, "target": [0.0, 0.0, 1.0, 0.0]})
    later = pl.DataFrame({"date": days, "target": [0.0, 0.0, 0.0, 1.0]})
    combined = equal_weight([early, late, later])
    assert combined["date"].to_list() == days[2:]
    assert combined["target"].to_list() == pytest.approx([0.5, 2 / 3])


def test_winter_half_decides_on_the_last_trading_day_before_the_change() -> None:
    days = [date(2020, 4, 29), date(2020, 4, 30), date(2020, 5, 4), date(2020, 10, 30), date(2020, 11, 2)]
    target = winter_half(pl.DataFrame({"date": [*days, date(2020, 11, 3)]}))["target"]
    assert target[:5].to_list() == [1.0, 0.0, 0.0, 1.0, 1.0]


def test_depositary_premium_converts_five_shares_at_the_exchange_rate() -> None:
    days = pl.date_range(date(2020, 1, 1), date(2020, 3, 10), eager=True)
    flat = [100.0] * len(days)
    receipts = pl.DataFrame({"date": days, "close": [*[16.0] * (len(days) - 1), 20.0]})
    shares = pl.DataFrame({"date": days, "close": flat})
    quotes = pl.DataFrame({"date": days, "spot_buy": [30.0] * len(days), "spot_sell": [30.0] * len(days)})
    target = depositary_premium(pl.DataFrame({"date": days}), receipts, shares, quotes)["target"]
    assert target[-1] == 1.0
    assert target[:-1].sum() == 0.0


def test_expected_dividend_uses_only_the_same_window_of_past_years() -> None:
    days = pl.date_range(date(2017, 1, 1), date(2020, 7, 31), eager=True)
    paid = [sum(day >= date(year, 7, 10) for year in (2017, 2018, 2019, 2020)) for day in days]
    spot = pl.DataFrame({"date": days, "close": [100.0] * len(days)})
    total = pl.DataFrame({"date": days, "price": [100.0 * float(np.exp(0.01 * count)) for count in paid]})
    query = pl.DataFrame({"date": [date(2020, 7, 1), date(2020, 7, 13)], "contract_month": ["202007"] * 2})
    assert expected_dividend_yield(query, spot, total)["dividend"].to_list() == pytest.approx([0.01, 0.0])
    unpaid = total.with_columns(pl.when(pl.col("date") < date(2020, 1, 1)).then("price").otherwise(100.0))
    assert expected_dividend_yield(query, spot, unpaid)["dividend"].to_list() == pytest.approx([0.01, 0.0])


def test_put_spread_loss_is_capped_and_uses_the_next_open() -> None:
    decided, entry, later = date(2020, 1, 15), date(2020, 1, 16), date(2020, 2, 19)
    rows = [
        (decided, "202001", 10000.0, "put", 0.1, 5),
        (entry, "202002", 10000.0, "put", 150.0, 10),
        (entry, "202002", 9900.0, "put", 110.0, 10),
        (entry, "202002", 9500.0, "put", 0.0, 0),
        (entry, "202002", 9400.0, "put", 30.0, 10),
        (later, "202002", 10000.0, "put", 900.0, 10),
    ]
    options = pl.DataFrame(
        rows, schema=["date", "expiry", "strike", "call_put", "open", "volume"], orient="row"
    )
    index = pl.DataFrame({"date": [decided], "close": [10050.0]})
    futures = pl.DataFrame({"date": [entry], "contract_month": ["202002"], "open": [10020.0]})
    settlements = pl.DataFrame({"date": [later], "expiry": ["202002"], "price": [9000.0]})
    [spread] = put_spreads(options, index, futures, settlements)
    assert (spread.entry, spread.short_strike, spread.long_strike) == (entry, 10000.0, 9400.0)
    assert (spread.credit, spread.payout) == (120.0, 600.0)
    assert spread.monthly_return(0.0) == pytest.approx(-480 / 10050)
    assert spread.cost > leg_cost(150.0) + leg_cost(30.0)


def test_index_neutral_return_ignores_pure_market_exposure() -> None:
    market = np.random.default_rng(1).normal(0.01, 0.05, 120)
    noise = np.random.default_rng(2).normal(0.0, 0.01, 120)
    assert index_neutral_return(0.5 * market + noise - noise.mean(), market)["p_value"] > 0.05
    skilled = index_neutral_return(0.5 * market + noise + 0.01, market)
    assert skilled["p_value"] < 0.001
    assert skilled["beta"] == pytest.approx(0.5, abs=0.05)


def test_partitions_never_expose_the_final_test_period(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UNLOCK_FINAL_TEST", raising=False)
    for code, day in (("CDF", "2021-12-30"), ("CAF", "2022-01-03")):
        folder = tmp_path / "stock" / code
        folder.mkdir(parents=True)
        pl.DataFrame([futures_row(day) | {"futures_id": code}]).write_parquet(folder / "2010-2029.parquet")
    loaded = load_partitions("stock", "futures_daily", pl.lit(True), tmp_path)
    assert loaded["futures_id"].to_list() == ["CDF"]


def test_tradable_count_uses_front_month_volume() -> None:
    days = pl.date_range(date(2020, 3, 1), date(2020, 3, 25), eager=True)
    rows = [
        (day, code, month, "position", volume)
        for day in days
        for code, volume in (("CDF", 500), ("ZZF", 5))
        for month in ("202003", "202004")
    ]
    bars = pl.DataFrame(
        rows, schema=["date", "futures_id", "contract_month", "session", "volume"], orient="row"
    )
    front = front_month(bars)
    assert front["contract_month"].unique().to_list() == ["202003"]
    assert tradable_by_month(front).row(0) == ("2020-03", 2, 1)


def test_half_spread_ignores_missing_quotes() -> None:
    front = pl.DataFrame(
        {
            "date": [date(2020, 3, 2)] * 3,
            "best_bid": [99.0, 0.0, 99.0],
            "best_ask": [101.0, 101.0, 0.0],
            "volume": [500, 500, 500],
        }
    )
    assert quoted_half_spread(front).row(0) == pytest.approx((2020, 0.01, 0.01))
