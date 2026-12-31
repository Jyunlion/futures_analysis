import argparse
import json

import polars as pl

from futures_research.dataset import load, split_bounds
from futures_research.revenue_futures import both_halves
from futures_research.revenue_low_turnover import assess_periods, evaluate, load_inputs
from futures_research.revenue_surprise import (
    FIRST_MONTH,
    MAX_DAILY_MOVE,
    decision_calendar,
    dividend_factors,
)

WINDOW = 252
MIN_DAYS = 200


def past_volatility(prices: pl.DataFrame, factors: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    move = pl.col("close") / pl.col("close").shift(1).over("stock_id") * pl.col("factor") - 1
    daily = (
        prices.filter(pl.col("close") > 0)
        .join(factors, on=["stock_id", "date"], how="left")
        .with_columns(pl.col("factor").fill_null(1.0))
        .sort("stock_id", "date")
        .with_columns(move.alias("move"))
        .with_columns(pl.when(pl.col("move").abs() <= MAX_DAILY_MOVE).then("move").alias("move"))
        .with_columns(
            pl.col("move").rolling_std(WINDOW, min_samples=MIN_DAYS).over("stock_id").alias("volatility")
        )
    )
    return (
        calendar.select("month", pl.col("decided").alias("date"))
        .join(daily.select("stock_id", "date", "volatility"), on="date")
        .drop_nulls("volatility")
        .select("month", "stock_id", "volatility")
    )


def rank_share(column: pl.Expr) -> pl.Expr:
    return (column.rank("average") / pl.len()).over("month")


def with_scores(table: pl.DataFrame, volatility: pl.DataFrame) -> pl.DataFrame:
    calmness = rank_share(-pl.col("volatility"))
    return (
        table.join(volatility, on=["month", "stock_id"])
        .with_columns(
            calmness.alias("calmness"), ((rank_share(pl.col("surprise")) + calmness) / 2).alias("blended")
        )
        .sort("month", "stock_id")
    )


def ranked_by(table: pl.DataFrame, score: str) -> pl.DataFrame:
    return table.with_columns(pl.col(score).alias("surprise"))


def load_scored() -> tuple[pl.DataFrame, pl.DataFrame]:
    table, benchmarks = load_inputs()
    volatility = past_volatility(
        both_halves("stock_price", "stock_daily"),
        dividend_factors(both_halves("stock_dividend", "dividend_result")),
        decision_calendar(load("taiex_daily", "stock_daily")["date"]),
    )
    return with_scores(table, volatility), benchmarks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempts", type=int, required=True)
    attempts = parser.parse_args().attempts
    scored, benchmarks = load_scored()
    training = scored.filter(pl.col("month").is_between(FIRST_MONTH, split_bounds("train")[1]))
    report = {
        **assess_periods(ranked_by(scored, "blended"), benchmarks, attempts),
        "explanation_calmness_only_train": evaluate(ranked_by(training, "calmness"), benchmarks).report,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
