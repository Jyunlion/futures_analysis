import json
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from futures_research.backtest import Backtester, continuous_close, performance
from futures_research.dataset import load, load_futures, split_bounds
from futures_research.outcomes import block_bootstrap, required_edge, simulate_year, summarize
from futures_research.paths import ARTIFACTS

CAPITAL = 1_000_000.0
TREND_LOOKBACK = 252
SHIFT_RUNS = 300
SEED = 20261229
NO_STOPS: dict[str, Any] = {
    "max_drawdown": 1.0,
    "max_daily_loss": 1.0,
    "max_trade_loss": 1.0,
    "allow_adding_to_losers": True,
}


def hold(frame: pl.DataFrame, leverage: float) -> pl.DataFrame:
    return frame.select("date", pl.lit(leverage).alias("target"))


def trend(frame: pl.DataFrame, leverage: float) -> pl.DataFrame:
    momentum = pl.col("continuous") / pl.col("continuous").shift(TREND_LOOKBACK) - 1
    return frame.select("date", (momentum.sign().fill_null(0.0) * leverage).alias("target"))


def yearly_outcomes(
    tester: Backtester, targets: pl.DataFrame, start: date, end: date, limits: dict[str, Any] = NO_STOPS
) -> dict[str, float]:
    days = targets.filter(pl.col("date").is_between(start, end))["date"]
    starts = (
        days.to_frame()
        .group_by_dynamic("date", every="1mo")
        .agg(pl.col("date").first().alias("first"))["first"]
    )
    finals, touched, stopped = [], [], []
    for first in starts:
        last = (
            first.replace(year=first.year + 1)
            if (first.month, first.day) != (2, 29)
            else date(first.year + 1, 2, 28)
        )
        if last > end:
            break
        result = tester.run(targets, first, last, **{**limits, "max_drawdown": 0.5})
        finals.append(result.daily["equity"][-1] / CAPITAL)
        stopped.append("drawdown_halt" in result.events["kind"].to_list())
        touched.append(bool((result.daily["equity"] >= 3 * CAPITAL).any()))
    return {**summarize(np.array(finals), np.array(touched), np.array(stopped)), "windows": len(finals)}


def daily_returns(equity: pl.Series) -> np.ndarray:
    path = np.concatenate([[CAPITAL], equity.to_numpy()])
    return np.asarray(path[1:] / path[:-1] - 1)


def evaluate(
    tester: Backtester, targets: pl.DataFrame, start: date, end: date, limits: dict[str, Any] = NO_STOPS
) -> dict[str, Any]:
    result = tester.run(targets, start, end, **limits)
    doubled = tester.run(targets, start, end, **limits, cost_multiplier=2.0)
    historical = tester.run(targets, start, end, **limits, current_products=False)
    kinds = result.events["kind"].value_counts().sort("kind").rows()
    return {
        **performance(result.daily["equity"].to_numpy()),
        "cost_paid": float(result.daily["cost"].sum()),
        "sharpe_double_cost": performance(doubled.daily["equity"].to_numpy())["sharpe"],
        "sharpe_products_of_the_time": performance(historical.daily["equity"].to_numpy())["sharpe"],
        "events": dict(kinds),
        "rolling_years": yearly_outcomes(tester, targets, start, end, limits),
        "bootstrap": simulate_year(block_bootstrap(daily_returns(result.daily["equity"]))),
    }


def shifted_signal_control(
    tester: Backtester, targets: pl.DataFrame, start: date, end: date, limits: dict[str, Any] = NO_STOPS
) -> dict[str, float]:
    window = targets.filter(pl.col("date").is_between(start, end))
    signal = window["target"].to_numpy()
    rng = np.random.default_rng(SEED)
    offsets = rng.integers(60, len(signal) - 60, SHIFT_RUNS)
    actual = performance(tester.run(window, start, end, **limits).daily["equity"].to_numpy())["sharpe"]
    control = np.array(
        [
            performance(
                tester.run(window.with_columns(pl.Series("target", np.roll(signal, k))), start, end, **limits)
                .daily["equity"]
                .to_numpy()
            )["sharpe"]
            for k in offsets
        ]
    )
    return {
        "sharpe": actual,
        "control_median": float(np.median(control)),
        "control_95th": float(np.quantile(control, 0.95)),
        "p_value": float((1 + (control >= actual).sum()) / (1 + len(control))),
    }


def total_return_0050() -> pl.DataFrame:
    prices = load("etf0050_daily", "stock_daily").filter(pl.col("close") > 0).select("date", "close")
    dividend = load("etf0050_dividend", "dividend_result").select(
        "date", (pl.col("before_price") / pl.col("after_price")).alias("dividend_factor")
    )
    split = (
        load("stock_split", "split")
        .filter(pl.col("stock_id") == "0050")
        .select("date", (pl.col("before_price") / pl.col("after_price")).alias("split_factor"))
    )
    joined = prices.join(dividend, on="date", how="left").join(split, on="date", how="left").fill_null(1.0)
    growth = (
        pl.col("close") / pl.col("close").shift(1) * pl.col("dividend_factor") * pl.col("split_factor")
    ).fill_null(1.0)
    return joined.select("date", growth.cum_prod().alias("index"))


def cash_benchmark(frame: pl.DataFrame, start: date, end: date) -> dict[str, Any]:
    window = frame.filter(pl.col("date").is_between(start, end))
    equity = window["index"].to_numpy() / window["index"][0] * CAPITAL
    returns = daily_returns(pl.Series(equity))
    return {
        **performance(equity),
        "from": str(window["date"][0]),
        "bootstrap": simulate_year(block_bootstrap(returns)),
    }


def crash_scenario(leverage: float, locked_days: int = 3) -> float:
    price = 37_000.0
    rows: list[tuple[object, ...]] = []
    for day in range(1, 11):
        if 3 <= day < 3 + locked_days:
            price = float(round(price * 0.9))
            prices = [price, price, price, price]
        elif day == 3 + locked_days:
            price = float(round(price * 0.95))
            prices = [price, price * 1.01, price * 0.97, price]
        else:
            prices = [price, price * 1.001, price * 0.999, price]
        rows.append((date(2026, 12, day), "202701", "position", *prices, price, 100_000))
    names = ["date", "contract_month", "session", "open", "high", "low", "close", "settlement", "volume"]
    bars = pl.DataFrame(rows, schema=names, orient="row")
    result = Backtester(bars).run(hold(bars, leverage), bars["date"][0], bars["date"][-1])
    return float(result.daily["equity"][-1] / CAPITAL - 1)


def main() -> None:
    bars = load_futures()
    tester = Backtester(bars)
    series = continuous_close(bars)
    report: dict[str, Any] = {}
    for period in ("train", "validation"):
        start, end = split_bounds(period)
        report[period] = {
            f"{name}_{leverage}x": evaluate(tester, build(series, leverage), start, end)
            for name, build in (("hold", hold), ("trend", trend))
            for leverage in (1.0, 2.0, 3.0)
        }
        report[period]["trend_control"] = shifted_signal_control(tester, trend(series, 1.0), start, end)
        report[period]["etf0050_total_return"] = cash_benchmark(total_return_0050(), start, end)
    report["crash_three_limit_down_days"] = {f"{lev}x": crash_scenario(lev) for lev in (1.0, 2.0, 3.0)}
    report["required_edge"] = [
        {"sharpe": sharpe, "volatility": volatility, **required_edge(sharpe, volatility)}
        for sharpe in (0.0, 0.5, 1.0, 1.5, 2.0)
        for volatility in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
    ]
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "baselines.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
