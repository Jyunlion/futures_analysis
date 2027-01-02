import argparse
import json
from datetime import date
from typing import Any

import polars as pl

from futures_research.backtest import Backtester, continuous_close
from futures_research.baselines import evaluate, hold, shifted_signal_control
from futures_research.dataset import final_test_unlocked, load_futures, split_bounds
from futures_research.experiments import STRATEGY_LIMITS
from futures_research.outcomes import GOAL_ANNUAL_RETURN, MAX_DRAWDOWN
from futures_research.paths import ARTIFACTS
from futures_research.signals import foreign_and_basis

LEVERAGE = 1.5
MIN_SHARPE_DOUBLE_COST = 0.8
MAX_CONTROL_P_VALUE = 0.05


def final_verdict(report: dict[str, Any]) -> dict[str, bool]:
    strategy = report["strategy"]
    return {
        "reaches_goal": strategy["annual_return"] >= GOAL_ANNUAL_RETURN,
        "drawdown_within_limit": strategy["max_drawdown"] <= MAX_DRAWDOWN,
        "matches_hold": strategy["sharpe"] >= report["hold"]["sharpe"],
        "survives_double_cost": strategy["sharpe_double_cost"] >= MIN_SHARPE_DOUBLE_COST,
        "beats_shifted_signals": report["control"]["p_value"] < MAX_CONTROL_P_VALUE,
    }


def check(tester: Backtester, targets: pl.DataFrame, start: date, end: date) -> dict[str, Any]:
    report: dict[str, Any] = {
        "from": str(start),
        "to": str(end),
        "strategy": evaluate(tester, targets, start, end, STRATEGY_LIMITS),
        "hold": evaluate(tester, hold(targets, 1.0), start, end),
        "control": shifted_signal_control(tester, targets, start, end, STRATEGY_LIMITS),
    }
    verdict = final_verdict(report)
    return {**report, "verdict": verdict, "passes": all(verdict.values())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("period", choices=["validation", "final_test"])
    period = parser.parse_args().period
    output = ARTIFACTS / f"final_check_{period}.json"
    if period == "final_test" and not final_test_unlocked():
        raise SystemExit("final test period is locked; the owner must approve unlocking it")
    if period == "final_test" and output.exists():
        raise SystemExit(f"the final test already ran; read {output}")
    bars = load_futures()
    targets = foreign_and_basis(continuous_close(bars)).with_columns(pl.col("target") * LEVERAGE)
    report = check(Backtester(bars), targets, *split_bounds(period))
    ARTIFACTS.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
