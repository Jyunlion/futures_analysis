import json
from datetime import date

import numpy as np
import polars as pl
import pytest

from futures_research.backtest import Backtester, continuous_close, performance
from futures_research.baselines import crash_scenario, hold, trend
from futures_research.dataset import ContractError, check_contract, load, repair_ranges, split_bounds
from futures_research.outcomes import block_bootstrap, simulate_year
from futures_research.paths import CONTRACTS
from futures_research.volatility_target import volatility_target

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


def test_yearly_simulation_stops_at_half() -> None:
    falling = np.full((1, 247), -0.01)
    assert simulate_year(falling)["p_stop"] == 1.0
    rising = np.full((1, 247), 0.005)
    assert simulate_year(rising)["p_triple"] == 1.0
    round_trip = np.concatenate([np.full((1, 130), 0.01), np.full((1, 117), -0.005)], axis=1)
    outcome = simulate_year(round_trip)
    assert (outcome["p_touch_triple"], outcome["p_triple"], outcome["p_stop"]) == (1.0, 0.0, 0.0)


def test_bootstrap_is_reproducible_and_keeps_blocks() -> None:
    values = np.arange(1000.0)
    sample = block_bootstrap(values, samples=50)
    assert np.array_equal(sample, block_bootstrap(values, samples=50))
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
