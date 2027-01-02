import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import polars as pl
import trading_core

from futures_research.dataset import load_futures
from futures_research.outcomes import TRADING_DAYS


@dataclass(frozen=True)
class Result:
    daily: pl.DataFrame
    events: pl.DataFrame


def yyyymmdd(day: date) -> int:
    return day.year * 10_000 + day.month * 100 + day.day


def to_int_dates(column: str = "date") -> pl.Expr:
    return pl.col(column).dt.strftime("%Y%m%d").cast(pl.Int32)


def expiry() -> pl.Expr:
    return contract_date(trading_core.expiry_date)


def contract_date(rule: Callable[[int], int]) -> pl.Expr:
    return (
        pl.col("contract_month")
        .cast(pl.UInt32)
        .map_elements(rule, return_dtype=pl.Int32)
        .cast(pl.String)
        .str.to_date("%Y%m%d")
    )


class Backtester:
    def __init__(self, bars: pl.DataFrame | None = None) -> None:
        self.bars = load_futures() if bars is None else bars
        columns = self.bars.select(
            to_int_dates(),
            (pl.col("session") == "after_market").alias("is_night"),
            pl.col("contract_month").cast(pl.UInt32),
            "open",
            "high",
            "low",
            "close",
            "settlement",
            "volume",
        )
        self._market = trading_core.Market(*(columns[name].to_list() for name in columns.columns))

    def run(self, targets: pl.DataFrame, start: date, end: date, **config: Any) -> Result:
        raw = self._market.backtest(
            targets.select(to_int_dates()).to_series().to_list(),
            targets["target"].to_list(),
            json.dumps(config),
            yyyymmdd(start),
            yyyymmdd(end),
        )
        events = pl.DataFrame(
            raw.pop("events"),
            schema=["date", "kind", "contract", "units", "price", "cost"],
            orient="row",
        )
        daily = pl.DataFrame(raw).with_columns(pl.col("date").cast(pl.String).str.to_date("%Y%m%d"))
        return Result(daily, events)


def gold_roll_day() -> pl.Expr:
    return contract_date(trading_core.gold_roll_date)


def continuous_close(
    bars: pl.DataFrame, roll_days_before_expiry: int = 2, roll_day: pl.Expr | None = None
) -> pl.DataFrame:
    day = bars.filter((pl.col("session") == "position") & (pl.col("volume") > 0))
    if roll_day is None:
        roll_day = expiry() - pl.duration(days=roll_days_before_expiry)
    marked = day.with_columns(
        roll_day.alias("roll_day"),
        pl.when(pl.col("settlement") > 0).then("settlement").otherwise("close").alias("mark"),
    ).sort("contract_month", "date")
    marked = marked.with_columns(pl.col("mark").shift(1).over("contract_month").alias("previous_mark"))
    held = (
        marked.filter(pl.col("date") < pl.col("roll_day"))
        .sort("date", "contract_month")
        .group_by("date", maintain_order=True)
        .first()
    )
    returns = (pl.col("mark") / pl.col("previous_mark") - 1).fill_null(0.0)
    return held.select("date", "contract_month", "mark", returns.alias("return")).with_columns(
        (1 + pl.col("return")).cum_prod().alias("continuous")
    )


def sharpe(returns: np.ndarray) -> float:
    volatility = float(returns.std() * np.sqrt(TRADING_DAYS))
    return float(returns.mean() * TRADING_DAYS / volatility) if volatility else 0.0


def performance(equity: np.ndarray, initial: float = 1_000_000.0) -> dict[str, float]:
    path = np.concatenate([[initial], equity])
    returns = path[1:] / path[:-1] - 1
    years = len(returns) / TRADING_DAYS
    drawdown = 1 - path / np.maximum.accumulate(path)
    return {
        "final": float(path[-1]),
        "annual_return": float((path[-1] / initial) ** (1 / years) - 1),
        "volatility": float(returns.std() * np.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(returns),
        "max_drawdown": float(drawdown.max()),
    }
