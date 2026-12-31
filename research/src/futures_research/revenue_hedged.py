import argparse
import json
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from futures_research.dataset import load, load_futures, split_bounds
from futures_research.limit_hits import tick_size
from futures_research.options import index_neutral_return, monthly_statistics
from futures_research.revenue_futures import SHARPE_MARGIN, both_halves
from futures_research.revenue_surprise import (
    FIRST_MONTH,
    MIN_NAMES,
    RESERVED,
    SEED,
    SHUFFLES,
    SIDE_SHARE,
    decision_calendar,
    load_panel,
)

EXPOSURE = 0.8
STOCK_FEE = 0.001425
STOCK_TAX = 0.003
MIN_SLIPPAGE = 0.001
INDEX_COST = 0.0003
MIN_TRAINING_SHARPE = 0.5


def one_way_cost(price: pl.Expr) -> pl.Expr:
    return STOCK_FEE + pl.max_horizontal(tick_size(price) / price, pl.lit(MIN_SLIPPAGE))


def with_trading_costs(table: pl.DataFrame, opens: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    entered = opens.select("stock_id", pl.col("date").alias("entry"), pl.col("open").alias("bought"))
    left = opens.select("stock_id", pl.col("date").alias("exit"), pl.col("open").alias("sold"))
    return (
        table.join(calendar.select("month", "entry", "exit"), on="month")
        .join(entered, on=["stock_id", "entry"])
        .join(left, on=["stock_id", "exit"], how="left")
        .with_columns(pl.col("sold").fill_null(pl.col("bought")))
        .with_columns(
            one_way_cost(pl.col("bought")).alias("buy_cost"),
            (one_way_cost(pl.col("sold")) + STOCK_TAX).alias("sell_cost"),
        )
        .drop("entry", "exit", "bought", "sold")
        .sort("month", "stock_id")
    )


def hedge_returns(index_futures: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    opens = index_futures.filter(pl.col("session") == "position", pl.col("open") > 0)
    entered = opens.select(pl.col("date").alias("entry"), "contract_month", pl.col("open").alias("bought"))
    left = opens.select(pl.col("date").alias("exit"), "contract_month", pl.col("open").alias("sold"))
    return (
        calendar.join(entered, on="entry")
        .join(left, on=["exit", "contract_month"])
        .sort("month", "contract_month")
        .group_by("month", maintain_order=True)
        .first()
        .select("month", (pl.col("sold") / pl.col("bought") - 1).alias("market"))
    )


def best_names(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.sort("surprise", maintain_order=True).tail(int(rows.height * SIDE_SHARE))


def stock_costs(baskets: list[pl.DataFrame], markets: list[float]) -> np.ndarray:
    costs = []
    held: dict[str, float] = {}
    sell_cost: dict[str, float] = {}
    for basket, market in zip(baskets, markets, strict=True):
        target = EXPOSURE / basket.height
        names = basket["stock_id"].to_list()
        buy_cost = dict(zip(names, basket["buy_cost"], strict=True))
        bought = sum(max(target - held.get(name, 0.0), 0.0) * buy_cost[name] for name in names)
        wanted = dict.fromkeys(names, target)
        sold = sum(
            max(weight - wanted.get(name, 0.0), 0.0) * sell_cost[name] for name, weight in held.items()
        )
        costs.append(bought + sold)
        gains = basket["return"].to_numpy()
        equity = 1 + EXPOSURE * (gains.mean() - market)
        held = {name: target * (1 + gain) / equity for name, gain in zip(names, gains, strict=True)}
        sell_cost = dict(zip(names, basket["sell_cost"], strict=True))
    costs[-1] += sum(weight * sell_cost[name] for name, weight in held.items())
    return np.array(costs)


def random_baskets(months: list[pl.DataFrame]) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    drawn = []
    for rows in months:
        returns = rows["return"].to_numpy()
        order = np.argsort(rng.random((SHUFFLES, len(returns))), axis=1)
        drawn.append(returns[order[:, : int(len(returns) * SIDE_SHARE)]].mean(axis=1))
    return np.asarray(np.mean(drawn, axis=0))


def evaluate(table: pl.DataFrame, hedge: pl.DataFrame) -> dict[str, Any]:
    clean = table.filter(~pl.col("corporate_action")).join(hedge, on="month")
    months = [rows for rows in clean.partition_by("month", maintain_order=True) if rows.height >= MIN_NAMES]
    baskets = [best_names(rows) for rows in months]
    markets = [rows["market"][0] for rows in months]
    market = np.array(markets)
    basket = np.array([rows["return"].to_numpy().mean() for rows in baskets])
    everything = np.array([rows["return"].to_numpy().mean() for rows in months])
    gross = EXPOSURE * (basket - market)
    cost = stock_costs(baskets, markets) + 2 * EXPOSURE * INDEX_COST
    hold = market - 2 * INDEX_COST
    return {
        "months": len(months),
        "stocks_held": float(np.mean([rows.height for rows in baskets])),
        "basket_monthly": float(basket.mean()),
        "all_stocks_monthly": float(everything.mean()),
        "market_monthly": float(market.mean()),
        "monthly_cost": float(cost.mean()),
        "without_cost": monthly_statistics(gross),
        "strategy": monthly_statistics(gross - cost),
        "double_cost": monthly_statistics(gross - 2 * cost),
        "unhedged": monthly_statistics(EXPOSURE * basket - cost),
        "hold": monthly_statistics(hold),
        "after_removing_market": index_neutral_return(gross - cost, hold),
        "p_value": float((1 + (random_baskets(months) >= basket.mean()).sum()) / (1 + SHUFFLES)),
    }


def verdict(report: dict[str, Any], attempts: int) -> dict[str, bool]:
    strategy, hold = report["strategy"], report["hold"]
    return {
        "beats_holding": strategy["sharpe"] >= hold["sharpe"] + SHARPE_MARGIN,
        "smaller_drawdown": strategy["max_drawdown"] < hold["max_drawdown"],
        "survives_double_cost": report["double_cost"]["sharpe"] > hold["sharpe"],
        "beats_random_baskets": report["p_value"] < 0.05 / attempts,
    }


def assess(
    table: pl.DataFrame,
    hedge: pl.DataFrame,
    train: tuple[date, date],
    validation: tuple[date, date],
    attempts: int,
) -> dict[str, Any]:
    trained = evaluate(table.filter(pl.col("month").is_between(*train)), hedge)
    passes = trained["strategy"]["sharpe"] >= MIN_TRAINING_SHARPE
    report: dict[str, Any] = {"attempts": attempts, "train": trained, "train_passes": passes}
    if not passes:
        return report
    validated = evaluate(table.filter(pl.col("month").is_between(*validation)), hedge)
    return {**report, "validation": validated, "verdict": verdict(validated, attempts)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempts", type=int, required=True)
    attempts = parser.parse_args().attempts
    calendar = decision_calendar(load("taiex_daily", "stock_daily")["date"])
    opens = both_halves("stock_price", "stock_daily").filter(pl.col("open") > 0)
    table = with_trading_costs(pl.concat([load_panel(""), load_panel(RESERVED)]), opens, calendar)
    report = assess(
        table,
        hedge_returns(load_futures(), calendar),
        (FIRST_MONTH, split_bounds("train")[1]),
        split_bounds("validation"),
        attempts,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
