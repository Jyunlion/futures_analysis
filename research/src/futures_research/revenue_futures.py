import argparse
import json
from typing import Any

import numpy as np
import polars as pl

from futures_research.dataset import load_futures, load_partitions, split_bounds
from futures_research.limit_hits import tick_size
from futures_research.options import monthly_statistics
from futures_research.revenue_surprise import (
    ANNOUNCED_BY,
    MIN_NAMES,
    RESERVED,
    SEED,
    SHUFFLES,
    SIDE_EXPOSURE,
    SIDE_SHARE,
    dividend_factors,
    shuffled_spreads,
    spread_return,
    surprises,
)
from futures_research.stock_futures import MIN_VOLUME, VOLUME_WINDOW, front_month, load_stock_futures

MIN_SLIPPAGE = 0.001
FEE_AND_TAX = 0.00022
INDEX_TICK = 1.0
INDEX_FEE_AND_TAX = 0.00004
LARGEST_ORDINARY_MOVE = 0.105
SHARPE_MARGIN = 0.15


def roll_calendar(index_futures: pl.DataFrame) -> pl.DataFrame:
    sessions = (
        index_futures.select("date")
        .unique()
        .sort("date")
        .with_columns(pl.col("date").shift(2).alias("decided"), pl.col("date").shift(1).alias("entry"))
    )
    announced = pl.col("decided").dt.day() >= ANNOUNCED_BY
    this_month = pl.col("decided").dt.truncate("1mo")
    return (
        index_futures.group_by("contract_month")
        .agg(pl.col("date").max())
        .filter(pl.col("date") < sessions["date"].max())
        .join(sessions, on="date")
        .sort("contract_month")
        .select(
            pl.col("contract_month").shift(-1).alias("contract"),
            "decided",
            "entry",
            pl.col("entry").shift(-1).alias("exit"),
            pl.when(announced).then(this_month).otherwise(this_month.dt.offset_by("-1mo")).alias("month"),
        )
        .drop_nulls()
    )


def tradable(bars: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    typical = pl.col("volume").rolling_median(VOLUME_WINDOW).over("futures_id")
    return (
        front_month(bars)
        .sort("futures_id", "date")
        .with_columns(typical.alias("typical"))
        .join(calendar.select("contract", pl.col("decided").alias("date")), on="date")
        .filter(pl.col("typical") >= MIN_VOLUME)
        .sort("typical", descending=True)
        .unique(["stock_id", "contract"], keep="first", maintain_order=True)
        .select("futures_id", "stock_id", "contract")
    )


def one_way_cost(price: pl.Expr) -> pl.Expr:
    return pl.max_horizontal(tick_size(price) / price, pl.lit(MIN_SLIPPAGE)) + FEE_AND_TAX


def contract_returns(bars: pl.DataFrame, calendar: pl.DataFrame, factors: pl.DataFrame) -> pl.DataFrame:
    held = (
        bars.filter(pl.col("settlement") > 0)
        .join(calendar, left_on="contract_month", right_on="contract")
        .filter(pl.col("date").is_between(pl.col("entry"), pl.col("exit")))
        .join(factors, on=["stock_id", "date"], how="left")
        .with_columns(pl.col("factor").fill_null(1.0))
        .sort("futures_id", "contract_month", "date")
    )
    after_entry = pl.col("date") > pl.col("entry")
    move = (
        pl.col("settlement")
        / pl.col("settlement").shift(1).over("futures_id", "contract_month")
        * pl.col("factor")
        - 1
    ).abs()
    return (
        held.with_columns(move.alias("move"))
        .group_by("futures_id", "contract_month", maintain_order=True)
        .agg(
            pl.col("month").first(),
            pl.col("open").first().alias("bought"),
            pl.when((pl.col("open").last() > 0) & (pl.col("date").last() == pl.col("exit").first()))
            .then(pl.col("open").last())
            .otherwise(pl.col("settlement").last())
            .alias("sold"),
            pl.col("factor").filter(after_entry).product().alias("factor"),
            (pl.col("move").filter(after_entry).max() > LARGEST_ORDINARY_MOVE)
            .fill_null(False)
            .alias("corporate_action"),
            (pl.col("date").first() == pl.col("entry").first()).alias("listed_at_entry"),
        )
        .filter(pl.col("listed_at_entry"), pl.col("bought") > 0)
        .select(
            "futures_id",
            pl.col("contract_month").alias("contract"),
            "month",
            (pl.col("sold") / pl.col("bought") * pl.col("factor") - 1).alias("return"),
            (one_way_cost(pl.col("bought")) + one_way_cost(pl.col("sold"))).alias("cost"),
            "corporate_action",
        )
    )


def index_returns(index_futures: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    opens = index_futures.filter(pl.col("session") == "position").select("date", "contract_month", "open")
    entry = opens.rename({"date": "entry", "contract_month": "contract", "open": "bought"})
    leave = opens.rename({"date": "exit", "contract_month": "contract", "open": "sold"})
    cost = 2 * INDEX_FEE_AND_TAX + INDEX_TICK / pl.col("bought") + INDEX_TICK / pl.col("sold")
    return (
        calendar.join(entry, on=["entry", "contract"])
        .join(leave, on=["exit", "contract"])
        .select("contract", (pl.col("sold") / pl.col("bought") - 1 - cost).alias("market"))
        .sort("contract")
    )


def panel(
    bars: pl.DataFrame, calendar: pl.DataFrame, revenue: pl.DataFrame, factors: pl.DataFrame
) -> pl.DataFrame:
    return (
        tradable(bars, calendar)
        .join(contract_returns(bars, calendar, factors), on=["futures_id", "contract"])
        .join(surprises(revenue), on=["stock_id", "month"])
        .sort("contract", "stock_id")
    )


def side_cost(scores: np.ndarray, costs: np.ndarray) -> float:
    size = int(len(scores) * SIDE_SHARE)
    order = np.argsort(scores, kind="stable")
    return float(SIDE_EXPOSURE * (costs[order[-size:]].mean() + costs[order[:size]].mean()))


def evaluate(table: pl.DataFrame, market: pl.DataFrame) -> dict[str, Any]:
    clean = table.filter(~pl.col("corporate_action"))
    rolls = [rows for rows in clean.partition_by("contract", maintain_order=True) if rows.height >= MIN_NAMES]
    columns = [tuple(rows[name].to_numpy() for name in ("surprise", "return", "cost")) for rows in rolls]
    gross = np.array([spread_return(scores, returns) for scores, returns, _ in columns])
    cost = np.array([side_cost(scores, costs) for scores, _, costs in columns])
    rng = np.random.default_rng(SEED)
    shuffled = np.stack([shuffled_spreads(returns, rng) for _, returns, _ in columns]).mean(axis=0)
    held = pl.DataFrame({"contract": [rows["contract"][0] for rows in rolls]}).join(market, on="contract")
    return {
        "months": len(rolls),
        "names_per_month": float(np.mean([rows.height for rows in rolls])),
        "fewest_names": min(rows.height for rows in rolls),
        "corporate_actions": int(table["corporate_action"].sum()),
        "monthly_mean_without_cost": float(gross.mean()),
        "monthly_cost": float(cost.mean()),
        "without_cost": monthly_statistics(gross),
        "strategy": monthly_statistics(gross - cost),
        "double_cost": monthly_statistics(gross - 2 * cost),
        "hold": monthly_statistics(held["market"].to_numpy()),
        "p_value": float((1 + (shuffled >= gross.mean()).sum()) / (1 + SHUFFLES)),
    }


def verdict(report: dict[str, Any], attempts: int) -> dict[str, bool]:
    strategy, hold = report["strategy"], report["hold"]
    return {
        "beats_holding": strategy["sharpe"] >= hold["sharpe"] + SHARPE_MARGIN,
        "smaller_drawdown": strategy["max_drawdown"] < hold["max_drawdown"],
        "survives_double_cost": report["double_cost"]["sharpe"] > hold["sharpe"],
        "beats_shuffled_signals": report["p_value"] < 0.05 / attempts,
    }


def both_halves(name: str, contract: str) -> pl.DataFrame:
    return pl.concat(load_partitions(f"{name}{suffix}", contract, pl.lit(True)) for suffix in ("", RESERVED))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempts", type=int, required=True)
    attempts = parser.parse_args().attempts
    index_futures = load_futures()
    calendar = roll_calendar(index_futures)
    table = panel(
        load_stock_futures(),
        calendar,
        both_halves("stock_revenue", "month_revenue"),
        dividend_factors(both_halves("stock_dividend", "dividend_result")),
    )
    validation = table.filter(pl.col("month").is_between(*split_bounds("validation")))
    report = evaluate(validation, index_returns(index_futures, calendar))
    print(json.dumps({"attempts": attempts, **report, "verdict": verdict(report, attempts)}, indent=2))


if __name__ == "__main__":
    main()
