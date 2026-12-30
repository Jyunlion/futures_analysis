import argparse
import json
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from futures_research.dataset import load, load_partitions, split_bounds
from futures_research.options import monthly_statistics
from futures_research.paths import CONFIG

SEED = 20261229
SHUFFLES = 5_000
HISTORY = 24
SIDE_SHARE = 0.2
SIDE_EXPOSURE = 0.5
COST_PER_TRADE = 0.002
MAX_DAILY_MOVE = 0.12
MIN_NAMES = 20
ANNOUNCED_BY = 10
TURNOVER_WINDOW = 20
MIN_TURNOVER = 50_000_000
FIRST_MONTH = date(2005, 2, 1)
MIN_VALIDATION_SHARPE = 0.5
RESERVED = "_reserved"
CONSOLIDATED_FROM = date(2013, 2, 1)
COMPARABLE_FROM = date(2014, 2, 1)


def surprises(revenue: pl.DataFrame) -> pl.DataFrame:
    comparable = ~pl.col("date").is_between(CONSOLIDATED_FROM, COMPARABLE_FROM, closed="left")
    growth = pl.col("revenue") - pl.col("revenue").shift(12).over("stock_id")
    monthly = (
        revenue.sort("stock_id", "date")
        .upsample("date", every="1mo", group_by="stock_id", maintain_order=True)
        .with_columns(pl.col("stock_id").forward_fill())
        .with_columns(pl.when(comparable).then(growth).alias("growth"))
    )
    past = pl.col("growth").shift(1)
    return monthly.select(
        "stock_id",
        pl.col("date").alias("month"),
        (
            (pl.col("growth") - past.rolling_mean(HISTORY).over("stock_id"))
            / past.rolling_std(HISTORY).over("stock_id")
        ).alias("surprise"),
    ).filter(pl.col("surprise").is_finite())


def decision_calendar(trading_days: pl.Series) -> pl.DataFrame:
    return (
        pl.DataFrame({"date": trading_days.unique().sort()})
        .with_columns(
            pl.col("date").dt.truncate("1mo").alias("month"), pl.col("date").shift(-1).alias("entry")
        )
        .filter(pl.col("date").dt.day() >= ANNOUNCED_BY)
        .group_by("month")
        .first()
        .sort("month")
        .select("month", pl.col("date").alias("decided"), "entry", pl.col("entry").shift(-1).alias("exit"))
        .drop_nulls()
    )


def liquid(prices: pl.DataFrame) -> pl.DataFrame:
    return (
        prices.sort("stock_id", "date")
        .with_columns(
            pl.col("turnover").rolling_median(TURNOVER_WINDOW).over("stock_id").alias("typical_turnover")
        )
        .filter(pl.col("typical_turnover") >= MIN_TURNOVER)
        .select("stock_id", "date")
    )


def dividend_factors(dividends: pl.DataFrame) -> pl.DataFrame:
    return (
        dividends.filter(pl.col("before_price") > 0, pl.col("after_price") > 0)
        .group_by("stock_id", "date")
        .agg((pl.col("before_price") / pl.col("after_price")).product().alias("factor"))
    )


def holding_returns(prices: pl.DataFrame, calendar: pl.DataFrame, factors: pl.DataFrame) -> pl.DataFrame:
    traded = (
        prices.filter(pl.col("open") > 0, pl.col("close") > 0)
        .join(factors, on=["stock_id", "date"], how="left")
        .sort("stock_id", "date")
        .with_columns(pl.col("factor").alias("recorded"), pl.col("factor").fill_null(1.0))
        .with_columns(pl.col("close").shift(1).over("stock_id").alias("previous"))
        .with_columns(
            (pl.col("close") / pl.col("previous") * pl.col("factor") - 1).abs().alias("move"),
            (
                (pl.col("change") == 0)
                & (pl.col("close") != pl.col("previous"))
                & pl.col("recorded").is_null()
            ).alias("unknown_reference"),
        )
    )
    held = traded.join_where(
        calendar.select("month", "entry", "exit"),
        pl.col("date") >= pl.col("entry"),
        pl.col("date") <= pl.col("exit"),
    ).sort("stock_id", "month", "date")
    after_entry = pl.col("date") > pl.col("entry")
    leave = (
        pl.when(pl.col("date").last() == pl.col("exit").first())
        .then(pl.col("open").last())
        .otherwise(pl.col("close").last())
    )
    return (
        held.group_by("stock_id", "month", maintain_order=True)
        .agg(
            (pl.col("date").first() == pl.col("entry").first()).alias("fillable"),
            (leave / pl.col("open").first() * pl.col("factor").filter(after_entry).product() - 1).alias(
                "return"
            ),
            (
                (pl.col("move").filter(after_entry).max() > MAX_DAILY_MOVE).fill_null(False)
                | pl.col("unknown_reference").filter(after_entry).any()
            ).alias("corporate_action"),
        )
        .filter("fillable")
        .drop("fillable")
    )


def panel(
    prices: pl.DataFrame, revenue: pl.DataFrame, dividends: pl.DataFrame, trading_days: pl.Series
) -> pl.DataFrame:
    calendar = decision_calendar(trading_days)
    chosen = liquid(prices).join(calendar.select("month", pl.col("decided").alias("date")), on="date")
    return (
        holding_returns(prices, calendar, dividend_factors(dividends))
        .join(chosen.select("stock_id", "month"), on=["stock_id", "month"])
        .join(surprises(revenue), on=["stock_id", "month"])
        .sort("month", "stock_id")
    )


def spread_return(scores: np.ndarray, returns: np.ndarray) -> float:
    size = int(len(scores) * SIDE_SHARE)
    order = np.argsort(scores, kind="stable")
    return float(SIDE_EXPOSURE * (returns[order[-size:]].mean() - returns[order[:size]].mean()))


def shuffled_spreads(returns: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    size = int(len(returns) * SIDE_SHARE)
    drawn = returns[np.argsort(rng.random((SHUFFLES, len(returns))), axis=1)]
    return np.asarray(SIDE_EXPOSURE * (drawn[:, -size:].mean(axis=1) - drawn[:, :size].mean(axis=1)))


def evaluate_period(table: pl.DataFrame) -> dict[str, Any]:
    clean = table.filter(~pl.col("corporate_action"))
    months = [
        (rows["surprise"].to_numpy(), rows["return"].to_numpy())
        for rows in clean.partition_by("month", maintain_order=True)
        if rows.height >= MIN_NAMES
    ]
    gross = np.array([spread_return(scores, returns) for scores, returns in months])
    rng = np.random.default_rng(SEED)
    shuffled = np.stack([shuffled_spreads(returns, rng) for _, returns in months]).mean(axis=0)
    cost = 2 * 2 * SIDE_EXPOSURE * COST_PER_TRADE
    return {
        "months": len(months),
        "names_per_month": float(np.mean([len(scores) for scores, _ in months])),
        "corporate_actions": int(table["corporate_action"].sum()),
        "monthly_mean_without_cost": float(gross.mean()),
        "monthly_mean": float(gross.mean() - cost),
        "monthly_mean_double_cost": float(gross.mean() - 2 * cost),
        "without_cost": monthly_statistics(gross),
        "strategy": monthly_statistics(gross - cost),
        "p_value": float((1 + (shuffled >= gross.mean()).sum()) / (1 + SHUFFLES)),
    }


def passes_training(report: dict[str, Any]) -> bool:
    return bool(report["monthly_mean"] > 0 and report["p_value"] < 0.05)


def passes_validation(report: dict[str, Any], attempts: int) -> dict[str, bool]:
    return {
        "enough_sharpe": report["strategy"]["sharpe"] >= MIN_VALIDATION_SHARPE,
        "survives_double_cost": report["monthly_mean_double_cost"] > 0,
        "beats_shuffled_signals": report["p_value"] < 0.05 / attempts,
    }


def replication_verdict(whole: dict[str, Any], halves: list[dict[str, Any]]) -> dict[str, bool]:
    return {
        "enough_sharpe": whole["strategy"]["sharpe"] >= MIN_VALIDATION_SHARPE,
        "survives_double_cost": whole["monthly_mean_double_cost"] > 0,
        "beats_shuffled_signals": whole["p_value"] < 0.05,
        "both_periods_profitable": all(half["monthly_mean"] > 0 for half in halves),
    }


def load_panel(suffix: str) -> pl.DataFrame:
    return panel(
        load_partitions(f"stock_price{suffix}", "stock_daily", pl.lit(True)),
        load_partitions(f"stock_revenue{suffix}", "month_revenue", pl.lit(True)),
        load_partitions(f"stock_dividend{suffix}", "dividend_result", pl.lit(True)),
        load("taiex_daily", "stock_daily")["date"],
    )


def in_training(table: pl.DataFrame) -> pl.DataFrame:
    return table.filter(pl.col("month").is_between(FIRST_MONTH, split_bounds("train")[1]))


def in_validation(table: pl.DataFrame) -> pl.DataFrame:
    return table.filter(pl.col("month").is_between(*split_bounds("validation")))


def run(attempts: int) -> dict[str, Any]:
    table = load_panel("")
    train = evaluate_period(in_training(table))
    report: dict[str, Any] = {"attempts": attempts, "train": train, "train_passes": passes_training(train)}
    if not report["train_passes"]:
        return report
    validation = evaluate_period(in_validation(table))
    return {**report, "validation": validation, "verdict": passes_validation(validation, attempts)}


def replicate() -> dict[str, Any]:
    table = load_panel(RESERVED)
    train, validation = evaluate_period(in_training(table)), evaluate_period(in_validation(table))
    whole = evaluate_period(pl.concat([in_training(table), in_validation(table)]))
    return {
        "whole": whole,
        "train": train,
        "validation": validation,
        "verdict": replication_verdict(whole, [train, validation]),
    }


def write_liquid_list(suffix: str) -> int:
    prices = load_partitions(f"stock_price{suffix}", "stock_daily", pl.col("date") >= str(FIRST_MONTH))
    codes = liquid(prices)["stock_id"].unique().sort().to_list()
    (CONFIG / f"stock_sample{suffix}_liquid.json").write_text(
        "[\n" + ",\n".join("  " + json.dumps({"stock_id": code}) for code in codes) + "\n]\n"
    )
    return len(codes)


def main() -> None:
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--attempts", type=int)
    action.add_argument("--replicate", action="store_true")
    action.add_argument("--list-liquid", action="store_true")
    parser.add_argument("--reserved", action="store_true")
    arguments = parser.parse_args()
    if arguments.list_liquid:
        print(write_liquid_list(RESERVED if arguments.reserved else ""))
        return
    print(json.dumps(replicate() if arguments.replicate else run(arguments.attempts), indent=2))


if __name__ == "__main__":
    main()
