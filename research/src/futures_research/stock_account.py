import json
from datetime import date
from typing import Any

import numpy as np
import polars as pl
import trading_core

from futures_research.backtest import Result, to_int_dates
from futures_research.dataset import load, split_bounds
from futures_research.dividend_yield import edge
from futures_research.outcomes import TRADING_DAYS
from futures_research.patient_holding import KEEP_SHARE, build_legs, capped_weights
from futures_research.revenue_futures import both_halves
from futures_research.revenue_low_turnover import buffered_baskets
from futures_research.revenue_low_volatility import load_scored, ranked_by
from futures_research.revenue_surprise import FIRST_MONTH, MAX_DAILY_MOVE, decision_calendar, dividend_factors
from futures_research.trend_hedge import (
    Legs,
    adjusted_prices,
    context,
    statistics,
    usable_months,
    with_market,
)

VARIANTS: dict[str, dict[str, float]] = {
    "main": {},
    "double_cost": {"cost_multiplier": 2.0},
    "one_dollar_commission": {"min_commission": 1.0},
    "dividends_taxed": {"dividend_tax_rate": 0.28},
}


def account_bars(prices: pl.DataFrame, factors: pl.DataFrame) -> pl.DataFrame:
    previous = pl.col("close").shift(1).over("stock_id")
    reference = pl.col("previous") - pl.col("cash_dividend")
    unexplained = (pl.col("close") / reference - 1).abs() > MAX_DAILY_MOVE
    unknown = (pl.col("change") == 0) & (pl.col("close") != pl.col("previous")) & pl.col("factor").is_null()
    return (
        prices.filter(pl.col("open") > 0, pl.col("close") > 0)
        .join(factors, on=["stock_id", "date"], how="left")
        .sort("stock_id", "date")
        .with_columns(previous.alias("previous"))
        .with_columns((pl.col("previous") * (1 - 1 / pl.col("factor"))).fill_null(0.0).alias("cash_dividend"))
        .with_columns(
            pl.when((unexplained | unknown).fill_null(False))
            .then(reference / pl.col("open"))
            .otherwise(1.0)
            .alias("share_ratio")
        )
        .select("date", "stock_id", "open", "close", "volume", "cash_dividend", "share_ratio")
        .sort("date", "stock_id")
    )


def account_baskets(names: dict[date, list[str]], calendar: pl.DataFrame) -> pl.DataFrame:
    decided = dict(zip(calendar["month"], calendar["decided"], strict=True))
    last = calendar.filter(pl.col("month") == max(names))["exit"][0]
    closing = calendar.filter(pl.col("entry") == last)["decided"][0]
    return pl.DataFrame(
        {
            "date": [*(decided[month] for month in names), closing],
            "stocks": [*names.values(), []],
        },
        schema={"date": pl.Date, "stocks": pl.List(pl.String)},
    )


def run_account(bars: pl.DataFrame, baskets: pl.DataFrame, **config: float) -> Result:
    names = baskets["stocks"].explode().drop_nulls().unique()
    window = bars.filter(
        pl.col("stock_id").is_in(names.to_list()),
        pl.col("date").is_between(baskets["date"].min(), pl.lit(baskets["date"].max()).dt.offset_by("10d")),
    )
    columns = window.with_columns(to_int_dates(), pl.col("stock_id").cast(pl.UInt32))
    market = trading_core.StockMarket(*(columns[name].to_list() for name in columns.columns))
    raw = market.backtest(
        baskets.select(to_int_dates()).to_series().to_list(),
        [[int(name) for name in basket] for basket in baskets["stocks"].to_list()],
        json.dumps(config),
    )
    events = pl.DataFrame(
        raw.pop("events"), schema=["date", "kind", "stock", "shares", "price", "cost"], orient="row"
    )
    return Result(
        pl.DataFrame(raw).with_columns(pl.col("date").cast(pl.String).str.to_date("%Y%m%d")), events
    )


def account_growth(result: Result, entry: date, leave: date) -> pl.DataFrame:
    return (
        result.daily.with_columns(pl.col("equity").pct_change().alias("growth"))
        .filter(pl.col("date").is_between(entry, leave))
        .select("date", "growth")
    )


def trading_summary(result: Result) -> dict[str, Any]:
    equity, cost, invested = (result.daily[name].to_numpy() for name in ("equity", "cost", "invested"))
    held = result.daily["holdings"].to_numpy()
    active = held > 0
    trades = result.events.group_by("kind").agg(
        pl.len().alias("events"),
        pl.col("cost").sum(),
        (pl.col("shares").abs() * pl.col("price")).median().alias("typical_amount"),
    )
    return {
        "annual_cost": float((cost / equity).sum() / active.sum() * TRADING_DAYS),
        "average_exposure": float((invested / equity)[active].mean()),
        "holdings": [int(held[active].min()), int(held.max())],
        "events": trades.sort("kind").to_dicts(),
    }


def core_legs(results: dict[str, Result], entry: date, leave: date, p_value: float) -> Legs:
    return with_market(
        account_growth(results["main"], entry, leave),
        account_growth(results["double_cost"], entry, leave),
        p_value,
    )


def main() -> None:
    scored, _ = load_scored()
    table = ranked_by(scored, "blended").filter(
        pl.col("month").is_between(FIRST_MONTH, split_bounds("train")[1])
    )
    calendar = decision_calendar(load("taiex_daily", "stock_daily")["date"])
    screened, screened_trading = build_legs(table, adjusted_prices(), calendar, capped_weights)
    chosen = buffered_baskets(usable_months(table), KEEP_SHARE)
    baskets = account_baskets(
        {basket["month"][0]: basket["stock_id"].to_list() for basket in chosen}, calendar
    )
    factors = dividend_factors(both_halves("stock_dividend", "dividend_result"))
    bars = account_bars(both_halves("stock_price", "stock_daily"), factors)
    results = {
        name: run_account(bars, baskets, max_drawdown=1.0, **config) for name, config in VARIANTS.items()
    }
    entry, leave = screened.days[0], screened.days[-1]
    legs = core_legs(results, entry, leave, screened.selection_p_value)
    market = context(legs)
    report = {
        "screened": statistics(screened.stock) | screened_trading,
        "daily_correlation": float(np.corrcoef(screened.stock, legs.stock)[0, 1]),
        "market": market,
        "verdict": edge(legs, market),
        "variants": {
            name: statistics(account_growth(result, entry, leave)["growth"].to_numpy())
            for name, result in results.items()
        },
        "trading": {name: trading_summary(result) for name, result in results.items()},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
