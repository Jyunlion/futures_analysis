import argparse
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from futures_research.dataset import check_contract, final_test_unlocked, load, load_futures, split_bounds
from futures_research.paths import BRONZE

SEED = 20261229
BOOTSTRAP_RUNS = 20_000
MULTIPLIER = 50.0
PREMIUM_TAX = 0.001
COMMISSION = 25.0
MIN_SLIPPAGE = 1.0
SLIPPAGE_RATE = 0.015
SETTLEMENT_TAX = 0.0001
WING = 0.95


@dataclass(frozen=True)
class Spread:
    entry: date
    settled: date
    expiry: str
    index: float
    short_strike: float
    long_strike: float
    credit: float
    payout: float
    future_entry: float
    settlement: float
    cost: float

    def monthly_return(self, cost_multiplier: float = 1.0) -> float:
        return (self.credit - self.payout - cost_multiplier * self.cost) / self.index

    def futures_return(self) -> float:
        return self.settlement / self.future_entry - 1


def load_monthly_options(until: date, bronze: Path = BRONZE) -> pl.DataFrame:
    if not final_test_unlocked():
        until = min(until, split_bounds("final_test")[0])
    files = [
        path for path in sorted((bronze / "txo_daily").glob("*.parquet")) if path.stem < f"{until:%Y-%m}"
    ]
    options = pl.concat(
        pl.read_parquet(path).filter(
            pl.col("expiry").str.contains(r"^\d{6}$"), pl.col("session") == "position"
        )
        for path in files
    )
    return check_contract(options, "option_daily").filter(pl.col("date") < until)


def leg_cost(premium: float, multiplier: float = MULTIPLIER) -> float:
    slippage = max(MIN_SLIPPAGE, premium * SLIPPAGE_RATE)
    return slippage + COMMISSION / multiplier + premium * PREMIUM_TAX


def nearest_traded_put(chain: pl.DataFrame, limit: float) -> tuple[float, float] | None:
    eligible = chain.filter(pl.col("strike") <= limit).sort("strike", descending=True)
    return (eligible["strike"][0], eligible["open"][0]) if len(eligible) else None


def put_spreads(
    options: pl.DataFrame, index: pl.DataFrame, futures: pl.DataFrame, settlements: pl.DataFrame
) -> list[Spread]:
    traded = options.filter(pl.col("call_put") == "put", pl.col("volume") > 0, pl.col("open") > 0)
    last_days = options.group_by("expiry").agg(pl.col("date").max()).sort("expiry")
    final = {row["expiry"]: (row["date"], row["price"]) for row in settlements.iter_rows(named=True)}
    closes = dict(index.select("date", "close").iter_rows())
    opens = {(row[0], row[1]): row[2] for row in futures.select("date", "contract_month", "open").iter_rows()}
    chains = traded.partition_by(["date", "expiry"], as_dict=True)
    trading_days = options["date"].unique().sort()
    spreads = []
    for (_, decided), (expiry, _) in zip(last_days.iter_rows(), last_days[1:].iter_rows(), strict=False):
        later = trading_days.filter(trading_days > decided)
        if not len(later) or expiry not in final or decided not in closes:
            continue
        entry, level = later[0], closes[decided]
        chain = chains.get((entry, expiry))
        future_entry = opens.get((entry, expiry), 0.0)
        if chain is None or future_entry <= 0:
            continue
        short, long = nearest_traded_put(chain, level), nearest_traded_put(chain, level * WING)
        if short is None or long is None or long[0] >= short[0]:
            continue
        settled, price = final[expiry]
        payout = max(short[0] - price, 0.0) - max(long[0] - price, 0.0)
        exercised = (price < short[0]) + (price < long[0])
        cost = leg_cost(short[1]) + leg_cost(long[1]) + exercised * (price * SETTLEMENT_TAX + COMMISSION / 50)
        spreads.append(
            Spread(
                entry,
                settled,
                expiry,
                level,
                short[0],
                long[0],
                short[1] - long[1],
                payout,
                future_entry,
                price,
                cost,
            )
        )
    return spreads


def monthly_statistics(returns: np.ndarray) -> dict[str, float]:
    path = np.concatenate([[1.0], np.cumprod(1 + returns)])
    volatility = float(returns.std() * 12**0.5)
    return {
        "annual_return": float(path[-1] ** (12 / len(returns)) - 1),
        "volatility": volatility,
        "sharpe": float(returns.mean() * 12 / volatility),
        "max_drawdown": float((1 - path / np.maximum.accumulate(path)).max()),
        "worst_month": float(returns.min()),
    }


def index_neutral_return(strategy: np.ndarray, market: np.ndarray) -> dict[str, float]:
    def alpha(chosen: np.ndarray) -> np.ndarray:
        own, other = strategy[chosen], market[chosen]
        centred = other - other.mean(axis=-1, keepdims=True)
        beta = (centred * own).sum(axis=-1) / (centred**2).sum(axis=-1)
        return np.asarray(own.mean(axis=-1) - beta * other.mean(axis=-1))

    draws = np.random.default_rng(SEED).integers(0, len(strategy), (BOOTSTRAP_RUNS, len(strategy)))
    resampled = alpha(draws)
    return {
        "annual_alpha": float(alpha(np.arange(len(strategy))) * 12),
        "beta": float(np.cov(strategy, market)[0, 1] / market.var(ddof=1)),
        "p_value": float((1 + (resampled <= 0).sum()) / (1 + BOOTSTRAP_RUNS)),
    }


def screen_put_spreads(period: str) -> dict[str, Any]:
    start, end = split_bounds(period)
    futures = load_futures().filter(pl.col("session") == "position")
    spreads = put_spreads(
        load_monthly_options(end),
        load("taiex_daily", "stock_daily"),
        futures,
        load("txo_final_settlement", "final_settlement"),
    )
    inside = [spread for spread in spreads if start <= spread.entry and spread.settled <= end]
    market = np.array([spread.futures_return() for spread in inside])
    returns = {
        multiplier: np.array([spread.monthly_return(multiplier) for spread in inside])
        for multiplier in (0, 1, 2)
    }
    return {
        "months": len(inside),
        "from": str(inside[0].entry),
        "to": str(inside[-1].settled),
        "hold": monthly_statistics(market),
        "strategy": monthly_statistics(returns[1]),
        "without_cost": monthly_statistics(returns[0]),
        "double_cost": monthly_statistics(returns[2]),
        "alpha": index_neutral_return(returns[1], market),
        "alpha_without_cost": index_neutral_return(returns[0], market),
        "average_credit": float(np.mean([spread.credit / spread.index for spread in inside])),
        "average_payout": float(np.mean([spread.payout / spread.index for spread in inside])),
        "average_cost": float(np.mean([spread.cost / spread.index for spread in inside])),
        "average_width": float(
            np.mean([(spread.short_strike - spread.long_strike) / spread.index for spread in inside])
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("period", choices=["train", "validation"])
    print(json.dumps(screen_put_spreads(parser.parse_args().period), indent=2))


if __name__ == "__main__":
    main()
