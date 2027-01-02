import json
from datetime import date
from typing import Any

import polars as pl

from futures_research.dataset import load, load_partitions, split_bounds
from futures_research.patient_holding import build_legs, capped_weights
from futures_research.revenue_futures import both_halves
from futures_research.revenue_hedged import with_trading_costs
from futures_research.revenue_low_volatility import past_volatility, rank_share, ranked_by, with_scores
from futures_research.revenue_surprise import FIRST_MONTH, decision_calendar, dividend_factors, load_panel
from futures_research.trend_hedge import adjusted_prices
from futures_research.trust_buying import improvement, summary

FINANCIAL_PREFIXES = ("28", "58", "60")
CONSOLIDATED_INCOME_FROM = date(2013, 1, 1)
CONSOLIDATED_BALANCE_FROM = date(2012, 1, 1)
KNOWN_BY = {3: (0, 5, 15), 6: (0, 9, 15), 9: (0, 11, 15), 12: (1, 4, 30)}
OLDEST_QUARTER = "16mo"
MIDDLE_RANK = 0.5
ATTEMPT = 32


def account(statements: pl.DataFrame, name: str) -> pl.DataFrame:
    return statements.filter(pl.col("type") == name).select("stock_id", "date", pl.col("value").alias(name))


def known_from(quarter_end: pl.Expr) -> pl.Expr:
    dates = [
        pl.when(quarter_end.dt.month() == month).then(pl.date(quarter_end.dt.year() + years, due_month, day))
        for month, (years, due_month, day) in KNOWN_BY.items()
    ]
    return pl.coalesce(dates)


def quarterly_profitability(income: pl.DataFrame, balance: pl.DataFrame) -> pl.DataFrame:
    year_before = pl.col("date").dt.offset_by("-12mo").dt.month_end()
    consolidated = pl.col("date") >= CONSOLIDATED_INCOME_FROM
    consolidated_assets = pl.col("assets_date") >= CONSOLIDATED_BALANCE_FROM
    assets = account(balance, "TotalAssets").rename({"date": "assets_date"})
    quarters = (
        account(income, "GrossProfit")
        .filter(~pl.col("stock_id").str.slice(0, 2).is_in(FINANCIAL_PREFIXES))
        .sort("stock_id", "date")
        .with_columns(
            pl.col("GrossProfit").rolling_sum(4).over("stock_id").alias("gross_profit"),
            pl.col("date").shift(3).over("stock_id").alias("first_quarter"),
            year_before.alias("assets_date"),
            consolidated.alias("consolidated"),
        )
    )
    same_reports = pl.col("consolidated") == (pl.col("first_quarter") >= CONSOLIDATED_INCOME_FROM)
    return (
        quarters.filter(
            pl.col("first_quarter") == pl.col("date").dt.offset_by("-9mo").dt.month_end(), same_reports
        )
        .join(assets, on=["stock_id", "assets_date"])
        .filter(pl.col("TotalAssets") > 0, consolidated_assets == pl.col("consolidated"))
        .select(
            "stock_id",
            pl.col("date").alias("quarter"),
            known_from(pl.col("date")).alias("known"),
            (pl.col("gross_profit") / pl.col("TotalAssets")).alias("profitability"),
        )
    )


def monthly_profitability(quarters: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    return (
        calendar.select("month", "decided")
        .join_where(quarters, pl.col("known") <= pl.col("decided"))
        .filter(pl.col("quarter") >= pl.col("decided").dt.offset_by(f"-{OLDEST_QUARTER}"))
        .sort("month", "stock_id", "quarter")
        .group_by("month", "stock_id", maintain_order=True)
        .last()
        .select("month", "stock_id", "profitability")
    )


def with_profitability_score(
    table: pl.DataFrame, profitability: pl.DataFrame, volatility: pl.DataFrame
) -> pl.DataFrame:
    covered = pl.col("profitability").count().over("month")
    share = (pl.col("profitability").rank("average").over("month") / covered).fill_null(MIDDLE_RANK)
    parts = rank_share(pl.col("surprise")) + pl.col("calmness") + pl.col("profit_rank")
    return (
        with_scores(table, volatility)
        .join(profitability, on=["month", "stock_id"], how="left")
        .with_columns(share.alias("profit_rank"))
        .with_columns((parts / 3).alias("three_way"))
        .sort("month", "stock_id")
    )


def rank_persistence(scored: pl.DataFrame) -> dict[str, float]:
    known = scored.drop_nulls("profitability").select("stock_id", "month", "profit_rank", "calmness")
    following = known.select(
        "stock_id",
        pl.col("month").dt.offset_by("1mo").alias("month"),
        pl.col("profit_rank").alias("previous_rank"),
    )
    pairs = known.join(following, on=["stock_id", "month"])
    return {
        "month_to_month": pairs.select(pl.corr("profit_rank", "previous_rank")).item(),
        "with_calmness": known.select(pl.corr("profit_rank", "calmness")).item(),
    }


def coverage(scored: pl.DataFrame) -> list[dict[str, Any]]:
    return (
        scored.group_by(pl.col("month").dt.year().alias("year"))
        .agg(pl.len().alias("rows"), pl.col("profitability").is_not_null().mean().alias("covered"))
        .sort("year")
        .to_dicts()
    )


def load_statements(name: str) -> pl.DataFrame:
    wanted = pl.col("type").is_in(["GrossProfit", "TotalAssets"])
    return load_partitions(
        name, "financial_statement", wanted & (pl.col("date") <= str(split_bounds("train")[1]))
    )


def main() -> None:
    calendar = decision_calendar(load("taiex_daily", "stock_daily")["date"])
    prices = both_halves("stock_price", "stock_daily")
    table = with_trading_costs(load_panel(""), prices.filter(pl.col("open") > 0), calendar).filter(
        pl.col("month").is_between(FIRST_MONTH, split_bounds("train")[1])
    )
    volatility = past_volatility(
        prices, dividend_factors(both_halves("stock_dividend", "dividend_result")), calendar
    )
    quarters = quarterly_profitability(load_statements("stock_income"), load_statements("stock_balance"))
    scored = with_profitability_score(table, monthly_profitability(quarters, calendar), volatility)
    adjusted = adjusted_prices()
    base, base_trading = build_legs(ranked_by(scored, "blended"), adjusted, calendar, capped_weights)
    legs, trading = build_legs(ranked_by(scored, "three_way"), adjusted, calendar, capped_weights)
    report = {
        "attempt": ATTEMPT,
        "coverage": coverage(scored),
        "ranks": rank_persistence(scored),
        "without_profitability": summary(base, base_trading),
        "with_profitability": summary(legs, trading),
        "improvement": improvement(legs, base),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
