import json
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from futures_research.dataset import load, split_bounds
from futures_research.dividend_yield import assess
from futures_research.revenue_hedged import EXPOSURE
from futures_research.revenue_low_turnover import buffered_baskets, replaced_share
from futures_research.revenue_low_volatility import load_scored, ranked_by
from futures_research.revenue_surprise import FIRST_MONTH, decision_calendar
from futures_research.trend_hedge import (
    Legs,
    adjusted_prices,
    holding_spans,
    selection_p_value,
    stock_values,
    usable_months,
    with_market,
)

KEEP_SHARE = 0.6
ATTEMPTS = 29


@dataclass(frozen=True)
class Holding:
    weights: dict[str, float]
    cost: float


def column(basket: pl.DataFrame, name: str) -> dict[str, float]:
    return dict(zip(basket["stock_id"], basket[name], strict=True))


def drifting_holdings(baskets: list[pl.DataFrame]) -> list[Holding]:
    holdings: list[Holding] = []
    held: dict[str, float] = {}
    sell_cost: dict[str, float] = {}
    for basket in baskets:
        names = basket["stock_id"].to_list()
        buy_cost = column(basket, "buy_cost")
        kept = {name: held[name] for name in names if name in held}
        added = [name for name in names if name not in held]
        room = max(EXPOSURE - sum(kept.values()), 0.0)
        bought = {name: room / len(added) for name in added}
        cost = sum(weight * sell_cost[name] for name, weight in held.items() if name not in kept)
        cost += sum(weight * buy_cost[name] for name, weight in bought.items())
        weights = kept | bought
        holdings.append(Holding(weights, cost))
        gains = column(basket, "return")
        equity = 1 + sum(weight * gains[name] for name, weight in weights.items())
        held = {name: weight * (1 + gains[name]) / equity for name, weight in weights.items()}
        sell_cost = column(basket, "sell_cost")
    final_sale = sum(weight * sell_cost[name] for name, weight in held.items())
    return [*holdings[:-1], Holding(holdings[-1].weights, holdings[-1].cost + final_sale)]


def growth_path(values: pl.DataFrame, holding: Holding, cost: float) -> pl.DataFrame:
    names = [name for name in values.columns if name != "date"]
    weights = np.array([holding.weights[name] for name in names])
    exposure = sum(holding.weights.values())
    worth = 1 + exposure * (values.select(names).to_numpy() @ (weights / weights.sum()) - 1)
    growth = worth / np.concatenate([[1.0], worth[:-1]])
    growth[0] *= 1 - cost
    return pl.DataFrame({"date": values["date"], "growth": growth})


def chained(paths: list[pl.DataFrame]) -> pl.DataFrame:
    return pl.concat(paths).group_by("date").agg(pl.col("growth").product() - 1).sort("date")


def build_legs(
    table: pl.DataFrame, prices: pl.DataFrame, calendar: pl.DataFrame
) -> tuple[Legs, dict[str, float]]:
    months = usable_months(table)
    baskets = buffered_baskets(months, KEEP_SHARE)
    holdings = drifting_holdings(baskets)
    spans = holding_spans(calendar)
    single, double = [], []
    for basket, holding in zip(baskets, holdings, strict=True):
        entry, leave = spans[basket["month"][0]]
        values = stock_values(basket, prices.filter(pl.col("date").is_between(entry, leave)), entry, leave)
        single.append(growth_path(values, holding, holding.cost))
        double.append(growth_path(values, holding, 2 * holding.cost))
    chosen = [
        sum(holding.weights[name] * gain for name, gain in column(basket, "return").items())
        / sum(holding.weights.values())
        for basket, holding in zip(baskets, holdings, strict=True)
    ]
    trading = {
        "replaced_monthly": replaced_share(baskets),
        "annual_cost": 12 * float(np.mean([holding.cost for holding in holdings])),
        "average_exposure": float(np.mean([sum(holding.weights.values()) for holding in holdings])),
        "largest_weight": max(max(holding.weights.values()) for holding in holdings),
    }
    legs = with_market(chained(single), chained(double), selection_p_value(months, float(np.mean(chosen))))
    return legs, trading


def beyond_market(stock: np.ndarray, index: np.ndarray) -> dict[str, float]:
    beta = float(np.cov(stock, index)[0, 1] / index.var(ddof=1))
    rest = stock - beta * index
    return {
        "beta": beta,
        "annual_alpha": float(rest.mean() * 247),
        "sharpe": float(rest.mean() / rest.std() * 247**0.5),
    }


def main() -> None:
    scored, _ = load_scored()
    table = ranked_by(scored, "blended")
    prices = adjusted_prices()
    calendar = decision_calendar(load("taiex_daily", "stock_daily")["date"])

    def period(start: date, end: date) -> tuple[Legs, dict[str, float]]:
        return build_legs(table.filter(pl.col("month").is_between(start, end)), prices, calendar)

    train, trading = period(FIRST_MONTH, split_bounds("train")[1])
    report: dict[str, Any] = {
        "trading": trading,
        "beyond_market": beyond_market(train.stock, train.index),
        "beyond_market_without_cost": beyond_market(2 * train.stock - train.stock_double_cost, train.index),
        **assess(train, lambda: period(*split_bounds("validation"))[0], ATTEMPTS),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
