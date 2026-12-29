import argparse
import json
from datetime import date
from typing import Any

import polars as pl

from futures_research.backtest import Backtester, continuous_close
from futures_research.baselines import evaluate, hold, shifted_signal_control
from futures_research.dataset import load_futures, split_bounds
from futures_research.paths import ARTIFACTS
from futures_research.signals import SIGNALS

STRATEGY_LIMITS: dict[str, Any] = {"max_drawdown": 1.0}
SHARPE_MARGIN = 0.15


def verdict(report: dict[str, Any], attempts: int) -> dict[str, bool]:
    train, validation = report["train"], report["validation"]
    strategy, benchmark = validation["strategy"], validation["hold"]
    return {
        "beats_hold_by_margin": strategy["sharpe"] >= benchmark["sharpe"] + SHARPE_MARGIN,
        "smaller_drawdown": strategy["max_drawdown"] < benchmark["max_drawdown"],
        "survives_double_cost": strategy["sharpe_double_cost"] > benchmark["sharpe"],
        "beats_shifted_signals": validation["control"]["p_value"] < 0.05 / attempts,
        "train_agrees": train["strategy"]["sharpe"] > train["hold"]["sharpe"],
    }


def next_day_returns(series: pl.DataFrame, targets: pl.DataFrame, start: date, end: date) -> dict[str, float]:
    joined = (
        series.select("date", pl.col("return").shift(-2).alias("later"))
        .join(targets, on="date")
        .filter(pl.col("date").is_between(start, end))
        .drop_nulls()
    )
    invested = joined.filter(pl.col("target") > 0)["later"]
    idle = joined.filter(pl.col("target") <= 0)["later"]
    return {
        "invested_share": len(invested) / len(joined),
        "annual_return_invested": float(invested.to_numpy().mean() * 247) if len(invested) else 0.0,
        "annual_return_idle": float(idle.to_numpy().mean() * 247) if len(idle) else 0.0,
    }


def first_active(targets: pl.DataFrame, start: date) -> date:
    active = targets.filter((pl.col("date") >= start) & (pl.col("target") != 0))["date"]
    return active[0] if len(active) else start


def run_experiment(name: str, attempts: int) -> dict[str, Any]:
    bars = load_futures()
    tester = Backtester(bars)
    series = continuous_close(bars)
    targets = SIGNALS[name](series)
    report: dict[str, Any] = {"attempts": attempts}
    for period in ("train", "validation"):
        start, end = split_bounds(period)
        start = first_active(targets, start)
        report[period] = {
            "from": str(start),
            "strategy": evaluate(tester, targets, start, end, STRATEGY_LIMITS),
            "hold": evaluate(tester, hold(series, 1.0), start, end),
            "control": shifted_signal_control(tester, targets, start, end, STRATEGY_LIMITS),
            "next_day": next_day_returns(series, targets, start, end),
        }
    return {**report, "verdict": verdict(report, attempts)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=sorted(SIGNALS))
    parser.add_argument("--attempts", type=int, required=True)
    arguments = parser.parse_args()
    report = run_experiment(arguments.name, arguments.attempts)
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / f"{arguments.name}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
