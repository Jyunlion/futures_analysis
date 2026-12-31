import json
from collections.abc import Callable
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from futures_research.dataset import load, split_bounds
from futures_research.outcomes import GOAL_ANNUAL_RETURN, MAX_DRAWDOWN, bootstrap_outcomes
from futures_research.revenue_futures import SHARPE_MARGIN, both_halves
from futures_research.revenue_low_volatility import load_scored, rank_share, ranked_by
from futures_research.revenue_surprise import FIRST_MONTH, decision_calendar
from futures_research.trend_hedge import Legs, context, period_legs, statistics

LOOKBACK_DAYS = 365
MIN_SHARPE = 0.67
MIN_SCALED_RETURN = 0.10
ATTEMPTS = 28


def paid_yield(dividends: pl.DataFrame, prices: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    decisions = calendar.select(
        "month", "decided", (pl.col("decided") - pl.duration(days=LOOKBACK_DAYS)).alias("oldest")
    )
    paid = (
        dividends.filter(pl.col("dividend") > 0)
        .join_where(
            decisions,
            pl.col("date") <= pl.col("decided"),
            pl.col("date") > pl.col("oldest"),
        )
        .group_by("month", "stock_id")
        .agg(pl.col("dividend").sum())
    )
    return (
        prices.filter(pl.col("close") > 0)
        .join(decisions, left_on="date", right_on="decided")
        .join(paid, on=["month", "stock_id"], how="left")
        .select("month", "stock_id", (pl.col("dividend").fill_null(0.0) / pl.col("close")).alias("yield"))
    )


def with_yield_score(scored: pl.DataFrame, yields: pl.DataFrame) -> pl.DataFrame:
    parts = rank_share(pl.col("surprise")) + pl.col("calmness") + rank_share(pl.col("yield"))
    return (
        scored.join(yields, on=["month", "stock_id"])
        .with_columns((parts / 3).alias("three_way"))
        .sort("month", "stock_id")
    )


def scale_to_drawdown(returns: np.ndarray) -> float:
    if statistics(returns)["max_drawdown"] <= MAX_DRAWDOWN:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        if statistics(returns * middle)["max_drawdown"] <= MAX_DRAWDOWN:
            low = middle
        else:
            high = middle
    return low


def improvement(legs: Legs, market: dict[str, Any]) -> dict[str, bool]:
    return {
        "beats_previous_selection": statistics(legs.stock)["sharpe"] >= MIN_SHARPE,
        **edge(legs, market),
        "beats_random_baskets": legs.selection_p_value < 0.05,
    }


def edge(legs: Legs, market: dict[str, Any]) -> dict[str, bool]:
    value, hold = statistics(legs.stock)["sharpe"], market["hold"]["sharpe"]
    return {
        "beats_holding": value >= hold + SHARPE_MARGIN,
        "beats_fund": value > market["fund"]["sharpe"],
        "survives_double_cost": statistics(legs.stock_double_cost)["sharpe"] > hold,
    }


def validation_verdict(
    legs: Legs,
    market: dict[str, Any],
    scaled: dict[str, float],
    combined: dict[str, float],
    attempts: int,
) -> dict[str, bool]:
    return {
        **edge(legs, market),
        "smaller_drawdown": scaled["max_drawdown"] < market["hold"]["max_drawdown"],
        "within_drawdown": scaled["max_drawdown"] <= MAX_DRAWDOWN,
        "beats_random_baskets": legs.selection_p_value < 0.05 / attempts,
        "reaches_return": combined["annual_return"] >= GOAL_ANNUAL_RETURN,
    }


def assess(train: Legs, load_validation: Callable[[], Legs], attempts: int = ATTEMPTS) -> dict[str, Any]:
    market = context(train)
    scale = scale_to_drawdown(train.stock)
    scaled = statistics(train.stock * scale)
    improved = improvement(train, market)
    report: dict[str, Any] = {
        "train": market,
        "double_cost": statistics(train.stock_double_cost),
        "improvement": improved,
        "scale": scale,
        "scaled": scaled,
        "scaled_odds": bootstrap_outcomes(train.stock * scale),
    }
    if not all(improved.values()) or scaled["annual_return"] < MIN_SCALED_RETURN:
        return report
    validation = load_validation()
    later = context(validation)
    later_scaled = statistics(validation.stock * scale)
    combined = statistics(np.concatenate([train.stock, validation.stock]) * scale)
    return {
        **report,
        "validation": later,
        "validation_double_cost": statistics(validation.stock_double_cost),
        "validation_scaled": later_scaled,
        "combined": combined,
        "validation_verdict": validation_verdict(validation, later, later_scaled, combined, attempts),
    }


def main() -> None:
    scored, _ = load_scored()
    yields = paid_yield(
        both_halves("stock_dividend", "dividend_result"),
        both_halves("stock_price", "stock_daily"),
        decision_calendar(load("taiex_daily", "stock_daily")["date"]),
    )
    legs: Callable[[date, date], Legs] = period_legs(ranked_by(with_yield_score(scored, yields), "three_way"))
    train = legs(FIRST_MONTH, split_bounds("train")[1])
    print(json.dumps(assess(train, lambda: legs(*split_bounds("validation"))), indent=2))


if __name__ == "__main__":
    main()
