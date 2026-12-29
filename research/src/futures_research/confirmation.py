import json

import numpy as np
import polars as pl

from futures_research.backtest import continuous_close
from futures_research.dataset import load, load_futures
from futures_research.paths import ARTIFACTS
from futures_research.signals import foreign_and_basis

COST_PER_TURNOVER = 0.0002
SHIFT_RUNS = 2000
SEED = 20261229
MARKETS = ("te", "tf")


def sharpe(returns: np.ndarray) -> float:
    return float(returns.mean() / returns.std() * 247**0.5)


def annual_mean(returns: np.ndarray) -> float:
    return float(returns.mean() * 247) if len(returns) else 0.0


def net_returns(target: np.ndarray, later: np.ndarray) -> np.ndarray:
    turnover = np.abs(np.diff(target, prepend=0.0))
    return np.asarray(target * later - turnover * COST_PER_TURNOVER)


def screen(series: pl.DataFrame, targets: pl.DataFrame) -> dict[str, float]:
    joined = (
        series.select("date", pl.col("return").shift(-2).alias("later")).join(targets, on="date").drop_nulls()
    )
    target, later = joined["target"].to_numpy(), joined["later"].to_numpy()
    actual = sharpe(net_returns(target, later))
    offsets = np.random.default_rng(SEED).integers(60, len(target) - 60, SHIFT_RUNS)
    control = np.array([sharpe(net_returns(np.roll(target, k), later)) for k in offsets])
    return {
        "days": len(target),
        "sharpe": actual,
        "hold_sharpe": sharpe(later),
        "control_median": float(np.median(control)),
        "p_value": float((1 + (control >= actual).sum()) / (1 + SHIFT_RUNS)),
        "annual_return_full": annual_mean(later[target == 1.0]),
        "annual_return_half": annual_mean(later[target == 0.5]),
        "annual_return_idle": annual_mean(later[target == 0.0]),
    }


def main() -> None:
    reference = foreign_and_basis(continuous_close(load_futures()))
    report = {}
    for market in MARKETS:
        series = continuous_close(load_futures(f"{market}_daily"))
        targets = foreign_and_basis(
            series,
            load(f"{market}_institutional", "futures_institutional"),
            load(f"{market}_spot_index", "stock_daily"),
        )
        overlap = targets.join(reference, on="date", suffix="_tx")
        report[market] = {
            **screen(series, targets),
            "signal_correlation_with_tx": overlap.select(pl.corr("target", "target_tx")).item(),
        }
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "confirmation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
