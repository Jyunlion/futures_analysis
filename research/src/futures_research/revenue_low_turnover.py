import argparse
import json
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from typing import Any

import numpy as np
import polars as pl

from futures_research.baselines import total_return_0050
from futures_research.dataset import load, load_futures, split_bounds
from futures_research.options import monthly_statistics
from futures_research.outcomes import GOAL_ANNUAL_RETURN, MAX_DRAWDOWN
from futures_research.revenue_futures import SHARPE_MARGIN, both_halves
from futures_research.revenue_hedged import (
    EXPOSURE,
    INDEX_COST,
    hedge_returns,
    random_baskets,
    stock_costs,
    with_trading_costs,
)
from futures_research.revenue_surprise import (
    FIRST_MONTH,
    MIN_NAMES,
    RESERVED,
    SHUFFLES,
    SIDE_SHARE,
    decision_calendar,
    load_panel,
)

KEEP_SHARE = 0.4
TRAINING_P_VALUE = 0.05


@dataclass(frozen=True)
class Period:
    strategy: np.ndarray
    report: dict[str, Any]


def fund_returns(index: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    entered = index.select(pl.col("date").alias("entry"), pl.col("index").alias("bought"))
    left = index.select(pl.col("date").alias("exit"), pl.col("index").alias("sold"))
    return (
        calendar.join(entered, on="entry")
        .join(left, on="exit")
        .select("month", (pl.col("sold") / pl.col("bought") - 1).alias("fund"))
    )


def buffered_names(rows: pl.DataFrame, held: set[str], keep_share: float = KEEP_SHARE) -> pl.DataFrame:
    ranked = rows.sort("surprise", maintain_order=True, descending=True)["stock_id"].to_list()
    size = int(len(ranked) * SIDE_SHARE)
    kept = [name for name in ranked[: int(len(ranked) * keep_share)] if name in held][:size]
    added = [name for name in ranked if name not in held][: size - len(kept)]
    return rows.filter(pl.col("stock_id").is_in(kept + added))


def with_measured_return(basket: pl.DataFrame) -> pl.DataFrame:
    measured = basket.filter(~pl.col("corporate_action"))["return"].mean()
    return basket.with_columns(
        pl.when("corporate_action").then(pl.lit(measured)).otherwise("return").alias("return")
    )


def buffered_baskets(months: list[pl.DataFrame], keep_share: float = KEEP_SHARE) -> list[pl.DataFrame]:
    baskets = []
    held: set[str] = set()
    for rows in months:
        basket = buffered_names(rows, held, keep_share)
        held = set(basket["stock_id"])
        baskets.append(with_measured_return(basket))
    return baskets


def replaced_share(baskets: list[pl.DataFrame]) -> float:
    names = [set(basket["stock_id"]) for basket in baskets]
    return float(np.mean([len(after - before) / len(after) for before, after in pairwise(names)]))


def evaluate(table: pl.DataFrame, benchmarks: pl.DataFrame) -> Period:
    joined = table.join(benchmarks, on="month")
    months = [rows for rows in joined.partition_by("month", maintain_order=True) if rows.height >= MIN_NAMES]
    baskets = buffered_baskets(months)
    basket = np.array([rows["return"].to_numpy().mean() for rows in baskets])
    clean = [rows.filter(~pl.col("corporate_action")) for rows in months]
    everything = np.array([rows["return"].to_numpy().mean() for rows in clean])
    cost = stock_costs(baskets, [0.0] * len(baskets))
    gross = EXPOSURE * basket
    hold = np.array([rows["market"][0] for rows in months]) - 2 * INDEX_COST
    fund = np.array([rows["fund"][0] for rows in months])
    strategy, double_cost = gross - cost, gross - 2 * cost
    report = {
        "months": len(months),
        "stocks_held": float(np.mean([rows.height for rows in baskets])),
        "replaced_monthly": replaced_share(baskets),
        "basket_monthly": float(basket.mean()),
        "all_stocks_monthly": float(everything.mean()),
        "monthly_cost": float(cost.mean()),
        "without_cost": monthly_statistics(gross),
        "strategy": monthly_statistics(strategy),
        "double_cost": monthly_statistics(double_cost),
        "all_stocks_without_cost": monthly_statistics(EXPOSURE * everything),
        "hold": monthly_statistics(hold),
        "fund": monthly_statistics(fund),
        "p_value": float((1 + (random_baskets(clean) >= basket.mean()).sum()) / (1 + SHUFFLES)),
    }
    return Period(strategy, report)


def edge(report: dict[str, Any], p_limit: float) -> dict[str, bool]:
    sharpe, hold = report["strategy"]["sharpe"], report["hold"]["sharpe"]
    return {
        "beats_holding": sharpe >= hold + SHARPE_MARGIN,
        "beats_fund": sharpe > report["fund"]["sharpe"],
        "survives_double_cost": report["double_cost"]["sharpe"] > hold,
        "beats_random_baskets": report["p_value"] < p_limit,
    }


def assess(
    table: pl.DataFrame,
    benchmarks: pl.DataFrame,
    train: tuple[date, date],
    validation: tuple[date, date],
    attempts: int,
) -> dict[str, Any]:
    trained = evaluate(table.filter(pl.col("month").is_between(*train)), benchmarks)
    training_edge = edge(trained.report, TRAINING_P_VALUE)
    shallow = trained.report["strategy"]["max_drawdown"] <= MAX_DRAWDOWN
    report: dict[str, Any] = {
        "attempts": attempts,
        "train": trained.report,
        "train_edge": training_edge,
        "train_within_drawdown": shallow,
    }
    if not (all(training_edge.values()) and shallow):
        return report
    validated = evaluate(table.filter(pl.col("month").is_between(*validation)), benchmarks)
    combined = monthly_statistics(np.concatenate([trained.strategy, validated.strategy]))
    drawdown = validated.report["strategy"]["max_drawdown"]
    return {
        **report,
        "validation": validated.report,
        "combined": combined,
        "verdict": {
            **edge(validated.report, 0.05 / attempts),
            "smaller_drawdown": drawdown < validated.report["hold"]["max_drawdown"],
            "reaches_goal": combined["annual_return"] >= GOAL_ANNUAL_RETURN and drawdown <= MAX_DRAWDOWN,
        },
    }


def load_inputs() -> tuple[pl.DataFrame, pl.DataFrame]:
    calendar = decision_calendar(load("taiex_daily", "stock_daily")["date"])
    opens = both_halves("stock_price", "stock_daily").filter(pl.col("open") > 0)
    table = with_trading_costs(pl.concat([load_panel(""), load_panel(RESERVED)]), opens, calendar)
    benchmarks = hedge_returns(load_futures(), calendar).join(
        fund_returns(total_return_0050(), calendar), on="month"
    )
    return table, benchmarks


def assess_periods(table: pl.DataFrame, benchmarks: pl.DataFrame, attempts: int) -> dict[str, Any]:
    train = (FIRST_MONTH, split_bounds("train")[1])
    return assess(table, benchmarks, train, split_bounds("validation"), attempts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempts", type=int, required=True)
    print(json.dumps(assess_periods(*load_inputs(), parser.parse_args().attempts), indent=2))


if __name__ == "__main__":
    main()
