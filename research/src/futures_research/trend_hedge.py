import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from futures_research.backtest import continuous_close, performance
from futures_research.baselines import total_return_0050
from futures_research.dataset import load, load_futures, split_bounds
from futures_research.outcomes import GOAL_ANNUAL_RETURN, MAX_DRAWDOWN, bootstrap_outcomes
from futures_research.revenue_futures import SHARPE_MARGIN, both_halves
from futures_research.revenue_hedged import EXPOSURE, INDEX_COST, random_baskets, stock_costs
from futures_research.revenue_low_turnover import buffered_baskets
from futures_research.revenue_low_volatility import load_scored, ranked_by
from futures_research.revenue_surprise import (
    FIRST_MONTH,
    MIN_NAMES,
    SHUFFLES,
    decision_calendar,
    dividend_factors,
)

TREND_WINDOW = 200
HEDGE = -0.8
EXTRA_LONG = 0.4
MIN_SHIFT = 60
TIMING_P_VALUE = 0.05
ATTEMPTS = 28


@dataclass(frozen=True)
class Legs:
    days: pl.Series
    stock: np.ndarray
    stock_double_cost: np.ndarray
    index: np.ndarray
    fund: np.ndarray
    weak: np.ndarray
    selection_p_value: float


def weak_market(index: pl.DataFrame) -> pl.DataFrame:
    average = pl.col("price").rolling_mean(TREND_WINDOW)
    return index.sort("date").select("date", (pl.col("price") < average).alias("weak")).drop_nulls()


def basket_path(basket: pl.DataFrame, window: pl.DataFrame, entry: date, leave: date) -> pl.DataFrame:
    values = stock_values(basket, window, entry, leave)
    return values.select("date", pl.mean_horizontal(pl.exclude("date")).alias("value"))


def stock_values(basket: pl.DataFrame, window: pl.DataFrame, entry: date, leave: date) -> pl.DataFrame:
    held = window.join(basket.filter(~pl.col("corporate_action")).select("stock_id"), on="stock_id")
    after_entry = pl.when(pl.col("date") > entry).then("factor").otherwise(1.0)
    price = pl.when(pl.col("date") == leave).then("open").otherwise("close")
    return (
        held.sort("stock_id", "date")
        .with_columns(
            (price * after_entry.cum_prod().over("stock_id") / pl.col("open").first().over("stock_id")).alias(
                "value"
            )
        )
        .pivot(on="stock_id", index="date", values="value")
        .sort("date")
        .fill_null(strategy="forward")
    )


def account_returns(paths: list[pl.DataFrame], costs: np.ndarray, exposure: float = EXPOSURE) -> pl.DataFrame:
    pieces = []
    for path, cost in zip(paths, costs, strict=True):
        worth = 1 + exposure * (path["value"].to_numpy() - 1)
        growth = worth / np.concatenate([[1.0], worth[:-1]])
        growth[0] *= 1 - cost
        pieces.append(pl.DataFrame({"date": path["date"], "growth": growth}))
    return pl.concat(pieces).group_by("date").agg(pl.col("growth").product() - 1).sort("date")


def filled_position(weak: np.ndarray, otherwise: float) -> np.ndarray:
    return np.where(weak, HEDGE, otherwise)


def combined_returns(
    stock: np.ndarray, index: np.ndarray, weak: np.ndarray, otherwise: float, cost: float
) -> np.ndarray:
    position = filled_position(weak, otherwise)
    turnover = np.abs(np.diff(position, prepend=0.0))
    return np.asarray(stock + position * index - turnover * cost)


def sharpe(returns: np.ndarray) -> float:
    return float(returns.mean() / returns.std() * 247**0.5)


def timing_p_value(legs: Legs, otherwise: float) -> float:
    actual = sharpe(combined_returns(legs.stock, legs.index, legs.weak, otherwise, INDEX_COST))
    shifted = [
        sharpe(combined_returns(legs.stock, legs.index, np.roll(legs.weak, days), otherwise, INDEX_COST))
        for days in range(MIN_SHIFT, len(legs.weak) - MIN_SHIFT)
    ]
    return float((1 + (np.array(shifted) >= actual).sum()) / (1 + len(shifted)))


def statistics(returns: np.ndarray) -> dict[str, float]:
    return performance(np.cumprod(1 + returns) * 1_000_000.0)


def describe(legs: Legs, otherwise: float) -> dict[str, Any]:
    returns = combined_returns(legs.stock, legs.index, legs.weak, otherwise, INDEX_COST)
    return {
        "strategy": statistics(returns),
        "double_cost": statistics(
            combined_returns(legs.stock_double_cost, legs.index, legs.weak, otherwise, 2 * INDEX_COST)
        ),
        "timing_p_value": timing_p_value(legs, otherwise),
        "odds": bootstrap_outcomes(returns),
    }


def context(legs: Legs) -> dict[str, Any]:
    return {
        "from": str(legs.days[0]),
        "to": str(legs.days[-1]),
        "days": len(legs.days),
        "weak_share": float(legs.weak.mean()),
        "weak_changes": int(np.abs(np.diff(legs.weak.astype(int))).sum()),
        "unhedged": statistics(legs.stock),
        "hold": statistics(legs.index),
        "fund": statistics(legs.fund),
        "index_annual_when_weak": float(legs.index[legs.weak].mean() * 247),
        "index_annual_otherwise": float(legs.index[~legs.weak].mean() * 247),
        "selection_p_value": legs.selection_p_value,
    }


def edge(report: dict[str, Any], market: dict[str, Any]) -> dict[str, bool]:
    value, hold = report["strategy"]["sharpe"], market["hold"]["sharpe"]
    return {
        "within_drawdown": report["strategy"]["max_drawdown"] <= MAX_DRAWDOWN,
        "beats_holding": value >= hold + SHARPE_MARGIN,
        "beats_fund": value > market["fund"]["sharpe"],
        "survives_double_cost": report["double_cost"]["sharpe"] > hold,
    }


def hedge_verdict(report: dict[str, Any], market: dict[str, Any]) -> dict[str, bool]:
    return {
        "within_drawdown": report["strategy"]["max_drawdown"] <= MAX_DRAWDOWN,
        "not_worse_than_unhedged": report["strategy"]["sharpe"] >= market["unhedged"]["sharpe"],
        "timing_beats_shifts": report["timing_p_value"] < TIMING_P_VALUE,
    }


def validation_verdict(
    report: dict[str, Any], market: dict[str, Any], combined: dict[str, float]
) -> dict[str, bool]:
    return {
        **edge(report, market),
        "smaller_drawdown": report["strategy"]["max_drawdown"] < market["hold"]["max_drawdown"],
        "selection_beats_random": market["selection_p_value"] < 0.05 / ATTEMPTS,
        "timing_not_worse_than_random": report["timing_p_value"] < 0.5,
        "reaches_return": combined["annual_return"] >= GOAL_ANNUAL_RETURN,
    }


def assess(train: Legs, validation_legs: Any) -> dict[str, Any]:
    market = context(train)
    hedged = describe(train, 0.0)
    report: dict[str, Any] = {
        "train": market,
        "hedge_only": hedged,
        "hedge_only_verdict": hedge_verdict(hedged, market),
    }
    if not all(report["hedge_only_verdict"].values()):
        return report
    extended = describe(train, EXTRA_LONG)
    report |= {"with_long": extended, "with_long_verdict": edge(extended, market)}
    if not all(report["with_long_verdict"].values()):
        return report
    validation: Legs = validation_legs()
    later, checked = context(validation), describe(validation, EXTRA_LONG)
    combined = statistics(
        np.concatenate(
            [
                combined_returns(legs.stock, legs.index, legs.weak, EXTRA_LONG, INDEX_COST)
                for legs in (train, validation)
            ]
        )
    )
    return {
        **report,
        "validation": later,
        "validation_with_long": checked,
        "combined": combined,
        "validation_verdict": validation_verdict(checked, later, combined),
    }


def adjusted_prices() -> pl.DataFrame:
    factors = dividend_factors(both_halves("stock_dividend", "dividend_result"))
    return (
        both_halves("stock_price", "stock_daily")
        .filter(pl.col("open") > 0, pl.col("close") > 0)
        .join(factors, on=["stock_id", "date"], how="left")
        .with_columns(pl.col("factor").fill_null(1.0))
        .select("stock_id", "date", "open", "close", "factor")
        .sort("date")
    )


def usable_months(table: pl.DataFrame) -> list[pl.DataFrame]:
    return [rows for rows in table.partition_by("month", maintain_order=True) if rows.height >= MIN_NAMES]


def holding_spans(calendar: pl.DataFrame) -> dict[date, tuple[date, date]]:
    return {month: (entry, leave) for month, _, entry, leave in calendar.iter_rows()}


def build_legs(table: pl.DataFrame, prices: pl.DataFrame, calendar: pl.DataFrame) -> Legs:
    months = usable_months(table)
    baskets = buffered_baskets(months)
    costs = stock_costs(baskets, [0.0] * len(baskets))
    spans = holding_spans(calendar)
    paths = []
    for basket in baskets:
        entry, leave = spans[basket["month"][0]]
        window = prices.filter(pl.col("date").is_between(entry, leave))
        paths.append(basket_path(basket, window, entry, leave))
    chosen = float(np.mean([basket["return"].to_numpy().mean() for basket in baskets]))
    return with_market(
        account_returns(paths, costs), account_returns(paths, 2 * costs), selection_p_value(months, chosen)
    )


def selection_p_value(months: list[pl.DataFrame], chosen: float) -> float:
    clean = [rows.filter(~pl.col("corporate_action")) for rows in months]
    return float((1 + (random_baskets(clean) >= chosen).sum()) / (1 + SHUFFLES))


def with_market(account: pl.DataFrame, double_cost: pl.DataFrame, p_value: float) -> Legs:
    daily = (
        account.join(double_cost.rename({"growth": "double"}), on="date")
        .join(continuous_close(load_futures()).select("date", "return"), on="date", how="left")
        .join(
            total_return_0050().select("date", (pl.col("index").pct_change()).alias("fund")),
            on="date",
            how="left",
        )
        .join(filled_signal(), on="date", how="left")
        .with_columns(pl.col("return", "fund").fill_null(0.0), pl.col("weak").fill_null(False))
        .sort("date")
    )
    return Legs(
        daily["date"],
        daily["growth"].to_numpy(),
        daily["double"].to_numpy(),
        daily["return"].to_numpy(),
        daily["fund"].to_numpy(),
        daily["weak"].to_numpy(),
        p_value,
    )


def filled_signal() -> pl.DataFrame:
    decided = weak_market(load("taiex_total_return", "total_return"))
    return decided.with_columns(pl.col("weak").shift(2)).drop_nulls()


def period_legs(table: pl.DataFrame) -> Callable[[date, date], Legs]:
    prices = adjusted_prices()
    calendar = decision_calendar(load("taiex_daily", "stock_daily")["date"])

    def legs(start: date, end: date) -> Legs:
        return build_legs(table.filter(pl.col("month").is_between(start, end)), prices, calendar)

    return legs


def main() -> None:
    scored, _ = load_scored()
    legs = period_legs(ranked_by(scored, "blended"))
    train = legs(FIRST_MONTH, split_bounds("train")[1])
    print(json.dumps(assess(train, lambda: legs(*split_bounds("validation"))), indent=2))


if __name__ == "__main__":
    main()
