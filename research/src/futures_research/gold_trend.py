import argparse
import json
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from futures_research.backtest import Backtester, continuous_close, gold_roll_day
from futures_research.baselines import NO_STOPS, daily_returns, evaluate, hold, shifted_signal_control
from futures_research.dataset import load, load_futures, split_bounds
from futures_research.experiments import STRATEGY_LIMITS, first_active
from futures_research.outcomes import MAX_DRAWDOWN
from futures_research.paths import ARTIFACTS
from futures_research.signals import exchange_rate

LOOKBACKS = (21, 63, 252)
GOLD: dict[str, Any] = {"market": "gold"}
MIN_SHARPE = 0.5
MIN_SHARPE_DOUBLE_COST = 0.4
MAX_CONTROL_P_VALUE = 0.1


def trend_votes(series: pl.DataFrame) -> pl.DataFrame:
    price = pl.col("continuous")
    votes = [(price / price.shift(days) - 1).sign() for days in LOOKBACKS]
    return series.select(
        "date", (pl.sum_horizontal(votes, ignore_nulls=False) / len(votes)).alias("target")
    ).fill_null(0.0)


def in_local_currency(dollar: pl.DataFrame, rates: pl.DataFrame) -> pl.DataFrame:
    return (
        dollar.sort("date")
        .join_asof(rates.sort("date"), on="date", strategy="backward")
        .with_columns((pl.col("rate") / pl.col("rate").shift(1)).fill_null(1.0).alias("currency"))
        .select("date", ((1 + pl.col("return")) * pl.col("currency") - 1).alias("return"))
    )


def splice(before: pl.DataFrame, after: pl.DataFrame) -> pl.DataFrame:
    first = after["date"].min()
    joined = pl.concat([before.filter(pl.col("date") <= first), after.filter(pl.col("date") > first)])
    return joined.with_columns((1 + pl.col("return")).cum_prod().alias("continuous"))


def signal_series(local: pl.DataFrame) -> pl.DataFrame:
    dollar = continuous_close(load_futures("gdf_daily"), roll_day=gold_roll_day())
    rates = exchange_rate(load("usd_twd", "exchange_rate"))
    traded = continuous_close(local, roll_day=gold_roll_day())
    return splice(in_local_currency(dollar, rates), traded.select("date", "return"))


def yearly_returns(daily: pl.DataFrame) -> dict[int, float]:
    grown = daily.with_columns(pl.Series("growth", 1 + daily_returns(daily["equity"])))
    years = grown.group_by(pl.col("date").dt.year().alias("year")).agg(pl.col("growth").product() - 1)
    return dict(years.sort("year").iter_rows())


def train_verdict(report: dict[str, Any]) -> dict[str, bool]:
    strategy = report["strategy"]
    years = sorted(report["years"].values())
    return {
        "enough_sharpe": strategy["sharpe"] >= MIN_SHARPE,
        "survives_double_cost": strategy["sharpe_double_cost"] >= MIN_SHARPE_DOUBLE_COST,
        "matches_holding_gold": strategy["sharpe"] >= report["hold"]["sharpe"],
        "drawdown_within_limit": strategy["max_drawdown"] <= MAX_DRAWDOWN,
        "positive_without_best_year": float(np.mean(years[:-1])) > 0,
        "beats_shifted_signals": report["control"]["p_value"] < MAX_CONTROL_P_VALUE,
    }


def run_period(tester: Backtester, targets: pl.DataFrame, start: date, end: date) -> dict[str, Any]:
    limits = {**STRATEGY_LIMITS, **GOLD}
    return {
        "from": str(start),
        "strategy": evaluate(tester, targets, start, end, limits),
        "hold": evaluate(tester, hold(targets, 1.0), start, end, {**NO_STOPS, **GOLD}),
        "control": shifted_signal_control(tester, targets, start, end, limits),
        "years": yearly_returns(tester.run(targets, start, end, **limits).daily),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("period", choices=["train", "validation"])
    period = parser.parse_args().period
    bars = load_futures("tgf_daily")
    targets = trend_votes(signal_series(bars))
    start, end = split_bounds(period)
    start = first_active(targets, max(start, bars["date"][0]))
    report = run_period(Backtester(bars), targets, start, end)
    if period == "train":
        report["verdict"] = train_verdict(report)
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / f"gold_trend_{period}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
