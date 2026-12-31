import json
from typing import Any

import polars as pl

from futures_research.dataset import load, load_partitions, split_bounds
from futures_research.dividend_yield import edge, scale_to_drawdown
from futures_research.outcomes import bootstrap_outcomes
from futures_research.patient_holding import beyond_market, build_legs, capped_weights
from futures_research.revenue_futures import both_halves
from futures_research.revenue_hedged import with_trading_costs
from futures_research.revenue_low_volatility import past_volatility, rank_share, ranked_by, with_scores
from futures_research.revenue_surprise import FIRST_MONTH, decision_calendar, dividend_factors, load_panel
from futures_research.trend_hedge import Legs, adjusted_prices, context, statistics

TRUST = "Investment_Trust"
WINDOW = 20
MIN_SHARPE_GAIN = 0.05
TRAINING_P_VALUE = 0.05
ATTEMPT = 31


def trust_net_shares(institutional: pl.DataFrame) -> pl.DataFrame:
    bought = pl.when(pl.col("investor") == TRUST).then(pl.col("buy") - pl.col("sell")).otherwise(0)
    return institutional.group_by("stock_id", "date").agg(bought.sum().alias("net"))


def trust_share(prices: pl.DataFrame, institutional: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    first_seen = institutional.group_by("stock_id").agg(pl.col("date").min().alias("covered_from"))
    daily = (
        prices.filter(pl.col("volume") > 0)
        .join(first_seen, on="stock_id")
        .join(trust_net_shares(institutional), on=["stock_id", "date"], how="left")
        .with_columns(
            pl.when(pl.col("date") >= pl.col("covered_from")).then(pl.col("net").fill_null(0)).alias("net")
        )
        .sort("stock_id", "date")
        .with_columns(
            (
                pl.col("net").rolling_sum(WINDOW, min_samples=WINDOW).over("stock_id")
                / pl.col("volume").rolling_sum(WINDOW, min_samples=WINDOW).over("stock_id")
            ).alias("trust")
        )
    )
    return (
        calendar.select("month", pl.col("decided").alias("date"))
        .join(daily.select("stock_id", "date", "trust"), on="date")
        .drop_nulls("trust")
        .select("month", "stock_id", "trust")
    )


def with_trust_score(table: pl.DataFrame, trust: pl.DataFrame, volatility: pl.DataFrame) -> pl.DataFrame:
    parts = rank_share(pl.col("surprise")) + pl.col("calmness") + rank_share(pl.col("trust"))
    return with_scores(table.join(trust, on=["month", "stock_id"]), volatility).with_columns(
        (parts / 3).alias("three_way")
    )


def improvement(legs: Legs, base: Legs) -> dict[str, bool]:
    gain = statistics(legs.stock)["sharpe"] - statistics(base.stock)["sharpe"]
    return {
        "beats_same_stocks_without_trust": gain >= MIN_SHARPE_GAIN,
        **edge(legs, context(legs)),
        "beats_random_baskets": legs.selection_p_value < TRAINING_P_VALUE,
    }


def summary(legs: Legs, trading: dict[str, float]) -> dict[str, Any]:
    scale = scale_to_drawdown(legs.stock)
    return {
        "trading": trading,
        "beyond_market": beyond_market(legs.stock, legs.index),
        "market": context(legs),
        "double_cost": statistics(legs.stock_double_cost),
        "scale": scale,
        "scaled": statistics(legs.stock * scale),
        "scaled_odds": bootstrap_outcomes(legs.stock * scale),
    }


def coverage(table: pl.DataFrame, scored: pl.DataFrame) -> list[dict[str, Any]]:
    year = pl.col("month").dt.year().alias("year")
    return (
        table.group_by(year)
        .agg(pl.len().alias("before"))
        .join(
            scored.group_by(year).agg(pl.len().alias("after"), (pl.col("trust") != 0).mean().alias("active")),
            on="year",
            how="left",
        )
        .sort("year")
        .to_dicts()
    )


def main() -> None:
    calendar = decision_calendar(load("taiex_daily", "stock_daily")["date"])
    prices = both_halves("stock_price", "stock_daily")
    end = split_bounds("train")[1]
    table = with_trading_costs(load_panel(""), prices.filter(pl.col("open") > 0), calendar).filter(
        pl.col("month").is_between(FIRST_MONTH, end)
    )
    institutional = load_partitions("stock_institutional", "stock_institutional", pl.col("date") <= str(end))
    volatility = past_volatility(
        prices, dividend_factors(both_halves("stock_dividend", "dividend_result")), calendar
    )
    scored = with_trust_score(table, trust_share(prices, institutional, calendar), volatility)
    adjusted = adjusted_prices()
    base, base_trading = build_legs(ranked_by(scored, "blended"), adjusted, calendar, capped_weights)
    legs, trading = build_legs(ranked_by(scored, "three_way"), adjusted, calendar, capped_weights)
    report = {
        "attempt": ATTEMPT,
        "coverage": coverage(table, scored),
        "without_trust": summary(base, base_trading),
        "with_trust": summary(legs, trading),
        "improvement": improvement(legs, base),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
