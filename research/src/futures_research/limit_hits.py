import argparse
import json
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from futures_research.dataset import load, load_partitions, split_bounds
from futures_research.options import monthly_statistics
from futures_research.revenue_surprise import (
    COST_PER_TRADE,
    FIRST_MONTH,
    SEED,
    SHUFFLES,
    SIDE_EXPOSURE,
    dividend_factors,
    holding_returns,
    liquid,
    passes_training,
    passes_validation,
)

MIN_SIDE = 5
MIN_SLIPPAGE = 0.001
WIDER_LIMIT_FROM = date(2015, 6, 1)
ROUNDING = 1e-6
TICKS = ((10, 0.01), (50, 0.05), (100, 0.1), (500, 0.5), (1000, 1.0))
LARGEST_TICK = 5.0


def tick_size(price: pl.Expr) -> pl.Expr:
    size = pl.lit(LARGEST_TICK)
    for ceiling, tick in reversed(TICKS):
        size = pl.when(price < ceiling).then(pl.lit(tick)).otherwise(size)
    return size


def slippage_rate(price: pl.Expr) -> pl.Expr:
    return pl.max_horizontal(tick_size(price) / price, pl.lit(MIN_SLIPPAGE))


def limit_days(prices: pl.DataFrame, factors: pl.DataFrame) -> pl.DataFrame:
    limit = pl.when(pl.col("date") >= WIDER_LIMIT_FROM).then(0.10).otherwise(0.07)
    raw_up = pl.col("reference") * (1 + limit)
    raw_down = pl.col("reference") * (1 - limit)
    up, down = tick_size(raw_up), tick_size(raw_down)
    highest = (raw_up / up + ROUNDING).floor() * up
    lowest = (raw_down / down - ROUNDING).ceil() * down
    ordinary = pl.col("factor").is_null() & pl.col("reference").is_not_null()
    within = pl.col("close").is_between(lowest - ROUNDING, highest + ROUNDING)
    return (
        prices.filter(pl.col("close") > 0)
        .sort("stock_id", "date")
        .with_columns(pl.col("close").shift(1).over("stock_id").alias("reference"))
        .join(factors, on=["stock_id", "date"], how="left")
        .select(
            "stock_id",
            "date",
            (ordinary & within & (pl.col("close") >= highest - ROUNDING)).fill_null(False).alias("up"),
            (ordinary & within & (pl.col("close") <= lowest + ROUNDING)).fill_null(False).alias("down"),
        )
    )


def month_end_calendar(trading_days: pl.Series) -> pl.DataFrame:
    return (
        pl.DataFrame({"date": trading_days.unique().sort()})
        .with_columns(
            pl.col("date").shift(-1).alias("entry"), pl.col("date").dt.truncate("1mo").alias("month")
        )
        .drop_nulls()
        .filter(pl.col("entry").dt.truncate("1mo") > pl.col("month"))
        .select("month", pl.col("date").alias("decided"), "entry", pl.col("entry").shift(-1).alias("exit"))
        .drop_nulls()
    )


def sides(hits: pl.DataFrame) -> pl.DataFrame:
    net = pl.col("ups") - pl.col("downs")
    return (
        hits.group_by("stock_id", pl.col("date").dt.truncate("1mo").alias("month"))
        .agg(
            pl.col("up").sum().cast(pl.Int64).alias("ups"), pl.col("down").sum().cast(pl.Int64).alias("downs")
        )
        .select(
            "stock_id",
            "month",
            pl.when(net > 0)
            .then(-1)
            .when((pl.col("ups") == 0) & (pl.col("downs") == 0))
            .then(1)
            .otherwise(0)
            .alias("side"),
        )
    )


def panel(prices: pl.DataFrame, dividends: pl.DataFrame, trading_days: pl.Series) -> pl.DataFrame:
    calendar = month_end_calendar(trading_days)
    factors = dividend_factors(dividends)
    chosen = liquid(prices).join(calendar.select("month", pl.col("decided").alias("date")), on="date")
    return (
        holding_returns(prices, calendar, factors)
        .join(chosen.select("stock_id", "month"), on=["stock_id", "month"])
        .join(sides(limit_days(prices, factors)), on=["stock_id", "month"])
        .sort("month", "stock_id")
    )


def spread_return(side: np.ndarray, returns: np.ndarray) -> float:
    return float(SIDE_EXPOSURE * (returns[side > 0].mean() - returns[side < 0].mean()))


def shuffled_spreads(side: np.ndarray, returns: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    longs, shorts = int((side > 0).sum()), int((side < 0).sum())
    drawn = returns[np.argsort(rng.random((SHUFFLES, len(returns))), axis=1)]
    return np.asarray(
        SIDE_EXPOSURE * (drawn[:, :longs].mean(axis=1) - drawn[:, longs : longs + shorts].mean(axis=1))
    )


def evaluate_period(table: pl.DataFrame) -> dict[str, Any]:
    clean = table.filter(~pl.col("corporate_action"))
    months = [
        (rows["side"].to_numpy(), rows["return"].to_numpy())
        for rows in clean.partition_by("month", maintain_order=True)
    ]
    active = [min((side > 0).sum(), (side < 0).sum()) >= MIN_SIDE for side, _ in months]
    traded = [month for month, enough in zip(months, active, strict=True) if enough]
    gross = np.zeros(len(months))
    gross[active] = [spread_return(side, returns) for side, returns in traded]
    cost = 2 * 2 * SIDE_EXPOSURE * COST_PER_TRADE * np.array(active)
    rng = np.random.default_rng(SEED)
    shuffled = np.sum([shuffled_spreads(side, returns, rng) for side, returns in traded], axis=0)
    return {
        "months": len(months),
        "months_traded": len(traded),
        "shorts_per_month": float(np.mean([(side < 0).sum() for side, _ in months])),
        "longs_per_month": float(np.mean([(side > 0).sum() for side, _ in months])),
        "corporate_actions": int(table["corporate_action"].sum()),
        "monthly_mean_without_cost": float(gross.mean()),
        "monthly_mean": float((gross - cost).mean()),
        "monthly_mean_double_cost": float((gross - 2 * cost).mean()),
        "without_cost": monthly_statistics(gross),
        "strategy": monthly_statistics(gross - cost),
        "p_value": float((1 + (shuffled >= gross.sum()).sum()) / (1 + SHUFFLES)),
    }


def run(attempts: int) -> dict[str, Any]:
    table = panel(
        load_partitions("stock_price", "stock_daily", pl.lit(True)),
        load_partitions("stock_dividend", "dividend_result", pl.lit(True)),
        load("taiex_daily", "stock_daily")["date"],
    )
    train = evaluate_period(table.filter(pl.col("month").is_between(FIRST_MONTH, split_bounds("train")[1])))
    report: dict[str, Any] = {"attempts": attempts, "train": train, "train_passes": passes_training(train)}
    if not report["train_passes"]:
        return report
    validation = evaluate_period(table.filter(pl.col("month").is_between(*split_bounds("validation"))))
    return {**report, "validation": validation, "verdict": passes_validation(validation, attempts)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempts", type=int, required=True)
    print(json.dumps(run(parser.parse_args().attempts), indent=2))


if __name__ == "__main__":
    main()
