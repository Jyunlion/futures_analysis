import json
from typing import Any

import polars as pl

from futures_research.backtest import Backtester, continuous_close
from futures_research.baselines import evaluate, hold, shifted_signal_control
from futures_research.dataset import load_futures, split_bounds
from futures_research.paths import ARTIFACTS

TARGET_VOLATILITY = 0.15
WINDOW = 20
MAX_LEVERAGE = 2.0
STRATEGY_LIMITS: dict[str, Any] = {"max_drawdown": 1.0}


def volatility_target(series: pl.DataFrame) -> pl.DataFrame:
    realized = pl.col("return").rolling_std(WINDOW) * 247**0.5
    leverage = (TARGET_VOLATILITY / realized).clip(0.0, MAX_LEVERAGE).fill_null(0.0).fill_nan(0.0)
    return series.select("date", leverage.alias("target"))


def main() -> None:
    bars = load_futures()
    tester = Backtester(bars)
    series = continuous_close(bars)
    targets = volatility_target(series)
    report = {}
    for period in ("train", "validation"):
        start, end = split_bounds(period)
        report[period] = {
            "strategy": evaluate(tester, targets, start, end, STRATEGY_LIMITS),
            "hold": evaluate(tester, hold(series, 1.0), start, end),
            "control": shifted_signal_control(tester, targets, start, end, STRATEGY_LIMITS),
        }
    (ARTIFACTS / "volatility_target.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
