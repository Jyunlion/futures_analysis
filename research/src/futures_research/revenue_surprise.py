import argparse
import json
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from futures_research.dataset import load_futures, load_partitions, split_bounds
from futures_research.options import monthly_statistics
from futures_research.paths import CONFIG
from futures_research.stock_futures import MIN_VOLUME, VOLUME_WINDOW, front_month

SEED = 20261229
SHUFFLES = 5_000
HISTORY = 24
SIDE_SHARE = 0.2
SIDE_EXPOSURE = 0.5
MIN_SLIPPAGE = 0.001
COMMISSION = 0.0002
TAX = 0.00002
MAX_DAILY_MOVE = 0.12
MIN_NAMES = 20


def surprises(revenue: pl.DataFrame) -> pl.DataFrame:
    monthly = (
        revenue.sort("stock_id", "date")
        .upsample("date", every="1mo", group_by="stock_id", maintain_order=True)
        .with_columns(pl.col("stock_id").forward_fill())
        .with_columns((pl.col("revenue") - pl.col("revenue").shift(12).over("stock_id")).alias("growth"))
    )
    past = pl.col("growth").shift(1)
    return monthly.select(
        "stock_id",
        "date",
        (
            (pl.col("growth") - past.rolling_mean(HISTORY).over("stock_id"))
            / past.rolling_std(HISTORY).over("stock_id")
        ).alias("surprise"),
    ).filter(pl.col("surprise").is_finite())


def roll_calendar(trading_days: pl.Series) -> pl.DataFrame:
    days = pl.DataFrame({"date": trading_days.unique().sort()})
    month = pl.col("date").dt.truncate("1mo")
    first_wednesday = month + pl.duration(days=(3 - month.dt.weekday().cast(pl.Int32)) % 7)
    decisions = (
        days.with_columns(month.alias("month"), pl.col("date").shift(-1).alias("entry"))
        .filter(pl.col("date") <= first_wednesday + pl.duration(days=12))
        .group_by("month")
        .last()
        .sort("month")
        .drop_nulls()
    )
    return decisions.select(
        "month",
        pl.col("date").alias("decided"),
        "entry",
        pl.col("entry").shift(-1).alias("exit"),
        pl.col("month").dt.offset_by("1mo").dt.strftime("%Y%m").alias("contract_month"),
    ).drop_nulls()


def tick_size(price: pl.Expr) -> pl.Expr:
    return (
        pl.when(price < 10)
        .then(0.01)
        .when(price < 50)
        .then(0.05)
        .when(price < 100)
        .then(0.1)
        .when(price < 500)
        .then(0.5)
        .when(price < 1000)
        .then(1.0)
        .otherwise(5.0)
    )


def window_returns(bars: pl.DataFrame, calendar: pl.DataFrame, factors: pl.DataFrame) -> pl.DataFrame:
    mark = pl.when(pl.col("settlement") > 0).then("settlement").otherwise("close")
    held = (
        bars.select("date", "futures_id", "stock_id", "contract_month", "open", "volume", mark.alias("mark"))
        .join(calendar, on="contract_month")
        .filter(pl.col("date") >= pl.col("entry"), pl.col("date") <= pl.col("exit"), pl.col("mark") > 0)
        .join(factors, on=["stock_id", "date"], how="left")
        .with_columns(pl.col("factor").fill_null(1.0))
        .with_columns(pl.when(pl.col("date") > pl.col("entry")).then("factor").otherwise(1.0).alias("factor"))
        .sort("futures_id", "month", "date")
    )
    group = ["futures_id", "month"]
    traded = (pl.col("volume") > 0) & (pl.col("open") > 0)
    move = (pl.col("mark") / pl.col("mark").shift(1) * pl.col("factor") - 1).abs()
    exit_price = (
        pl.when((pl.col("date").last() == pl.col("exit").first()) & traded.last())
        .then(pl.col("open").last())
        .otherwise(pl.col("mark").last())
    )
    result = held.group_by(group, maintain_order=True).agg(
        pl.col("stock_id").first(),
        ((pl.col("date").first() == pl.col("entry").first()) & traded.first()).alias("fillable"),
        pl.col("open").first().alias("entry_price"),
        exit_price.alias("exit_price"),
        pl.col("factor").product().alias("factor"),
        move.max().alias("largest_move"),
    )
    entry, leave = pl.col("entry_price"), pl.col("exit_price")
    side_cost = [
        pl.max_horizontal(tick_size(price) / price, MIN_SLIPPAGE) + COMMISSION + TAX
        for price in (entry, leave)
    ]
    return result.filter("fillable").select(
        *group,
        "stock_id",
        (leave / entry * pl.col("factor") - 1).alias("return"),
        (side_cost[0] + side_cost[1]).alias("cost"),
        (pl.col("largest_move") > MAX_DAILY_MOVE).fill_null(False).alias("corporate_action"),
    )


def eligible(bars: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    volumes = front_month(bars).with_columns(
        pl.col("volume").rolling_median(VOLUME_WINDOW).over("futures_id").alias("typical_volume")
    )
    return (
        volumes.join(calendar.select("month", pl.col("decided").alias("date")), on="date")
        .filter(pl.col("typical_volume") >= MIN_VOLUME)
        .sort("typical_volume", descending=True)
        .unique(["month", "stock_id"], keep="first", maintain_order=True)
        .select("month", "futures_id")
    )


def panel(
    bars: pl.DataFrame, revenue: pl.DataFrame, dividends: pl.DataFrame, trading_days: pl.Series
) -> pl.DataFrame:
    calendar = roll_calendar(trading_days)
    factors = dividends.filter(pl.col("after_price") > 0).select(
        "stock_id", "date", (pl.col("before_price") / pl.col("after_price")).alias("factor")
    )
    return (
        window_returns(bars, calendar, factors)
        .join(eligible(bars, calendar), on=["month", "futures_id"])
        .join(surprises(revenue).rename({"date": "month"}), on=["month", "stock_id"])
        .sort("month", "futures_id")
    )


def long_short(scores: np.ndarray, returns: np.ndarray, costs: np.ndarray, multiplier: float) -> float:
    size = int(len(scores) * SIDE_SHARE)
    order = np.argsort(scores, kind="stable")
    low, high = order[:size], order[-size:]
    gross = returns[high].mean() - returns[low].mean()
    return float(SIDE_EXPOSURE * (gross - multiplier * (costs[high].mean() + costs[low].mean())))


def evaluate_period(table: pl.DataFrame, market: pl.DataFrame) -> dict[str, Any]:
    clean = table.filter(~pl.col("corporate_action"))
    months = [
        (month, rows["surprise"].to_numpy(), rows["return"].to_numpy(), rows["cost"].to_numpy())
        for (month,), rows in clean.partition_by("month", as_dict=True, maintain_order=True).items()
        if rows.height >= MIN_NAMES
    ]
    series = {
        name: np.array([long_short(score, value, cost, multiplier) for _, score, value, cost in months])
        for name, multiplier in (("without_cost", 0.0), ("strategy", 1.0), ("double_cost", 2.0))
    }
    rng = np.random.default_rng(SEED)
    shuffled = np.array(
        [
            monthly_statistics(
                np.array(
                    [long_short(rng.permutation(score), value, cost, 1.0) for _, score, value, cost in months]
                )
            )["sharpe"]
            for _ in range(SHUFFLES)
        ]
    )
    actual = monthly_statistics(series["strategy"])
    held = market.filter(pl.col("month").is_in([month for month, *_ in months]))["return"].to_numpy()
    return {
        "months": len(months),
        "names_per_month": float(np.mean([len(score) for _, score, _, _ in months])),
        "corporate_actions": int(table["corporate_action"].sum()),
        **{name: monthly_statistics(values) for name, values in series.items()},
        "hold": monthly_statistics(held),
        "correlation_with_index": float(np.corrcoef(series["strategy"], held)[0, 1]),
        "average_round_trip_cost": float(clean["cost"].to_numpy().mean()),
        "p_value": float((1 + (shuffled >= actual["sharpe"]).sum()) / (1 + SHUFFLES)),
    }


def index_returns(futures: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    opens = futures.filter(pl.col("session") == "position").select("date", "contract_month", "open")
    return (
        calendar.join(opens.rename({"date": "entry", "open": "bought"}), on=["entry", "contract_month"])
        .join(opens.rename({"date": "exit", "open": "sold"}), on=["exit", "contract_month"])
        .select("month", (pl.col("sold") / pl.col("bought") - 1).alias("return"))
        .sort("month")
    )


def verdict(report: dict[str, dict[str, Any]], attempts: int) -> dict[str, bool]:
    train, validation = report["train"], report["validation"]
    hold = validation["hold"]
    return {
        "beats_hold_by_margin": validation["strategy"]["sharpe"] >= hold["sharpe"] + 0.15,
        "smaller_drawdown": validation["strategy"]["max_drawdown"] < hold["max_drawdown"],
        "survives_double_cost": validation["double_cost"]["sharpe"] > hold["sharpe"],
        "beats_shuffled_signals": validation["p_value"] < 0.05 / attempts,
        "train_agrees": train["strategy"]["sharpe"] > max(0.0, train["hold"]["sharpe"]),
    }


def run(attempts: int) -> dict[str, Any]:
    underlyings = pl.DataFrame(json.loads((CONFIG / "stock_futures_underlyings.json").read_text()))
    bars = load_partitions(
        "stock_futures_daily",
        "futures_daily",
        (pl.col("session") == "position") & pl.col("contract_month").str.contains(r"^\d{6}$"),
    ).join(underlyings.select(pl.col("code").alias("futures_id"), "stock_id"), on="futures_id")
    futures = load_futures()
    table = panel(
        bars,
        load_partitions("stock_revenue", "month_revenue", pl.lit(True)),
        load_partitions("stock_dividend", "dividend_result", pl.lit(True)),
        futures["date"],
    )
    market = index_returns(futures, roll_calendar(futures["date"]))
    report: dict[str, Any] = {"attempts": attempts}
    for period, earliest in (("train", date(2011, 1, 1)), ("validation", date(2014, 1, 1))):
        end = split_bounds(period)[1]
        report[period] = evaluate_period(table.filter(pl.col("month").is_between(earliest, end)), market)
    return {**report, "verdict": verdict(report, attempts)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempts", type=int, required=True)
    print(json.dumps(run(parser.parse_args().attempts), indent=2))


if __name__ == "__main__":
    main()
