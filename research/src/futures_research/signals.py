from collections.abc import Callable

import polars as pl

from futures_research.dataset import load

TARGET_VOLATILITY = 0.15
VOLATILITY_WINDOW = 20
MAX_LEVERAGE = 2.0
REFERENCE_WINDOW = 60
MONTH = 20
FIRST_DAYS_OF_MONTH = 3
FOREIGN_INVESTORS = "外資"

Signal = Callable[[pl.DataFrame], pl.DataFrame]


def volatility_target(series: pl.DataFrame) -> pl.DataFrame:
    realized = pl.col("return").rolling_std(VOLATILITY_WINDOW) * 247**0.5
    leverage = (TARGET_VOLATILITY / realized).clip(0.0, MAX_LEVERAGE).fill_null(0.0).fill_nan(0.0)
    return series.select("date", leverage.alias("target"))


def long_when(frame: pl.DataFrame, condition: pl.Expr) -> pl.DataFrame:
    return frame.select("date", condition.fill_null(False).cast(pl.Float64).alias("target"))


def foreign_position(series: pl.DataFrame, positions: pl.DataFrame | None = None) -> pl.DataFrame:
    source = load("tx_institutional", "futures_institutional") if positions is None else positions
    net = source.filter(pl.col("investor") == FOREIGN_INVESTORS).select(
        "date", (pl.col("long_open_interest") - pl.col("short_open_interest")).alias("net")
    )
    joined = series.select("date").join(net, on="date", how="left").sort("date")
    return long_when(joined, pl.col("net") > pl.col("net").rolling_mean(REFERENCE_WINDOW))


def basis_discount(series: pl.DataFrame, spot: pl.DataFrame | None = None) -> pl.DataFrame:
    source = load("taiex_daily", "stock_daily") if spot is None else spot
    joined = (
        series.select("date", "mark")
        .join(source.select("date", pl.col("close").alias("spot")), on="date", how="left")
        .sort("date")
        .with_columns((pl.col("mark") / pl.col("spot") - 1).alias("basis"))
    )
    return long_when(
        joined, pl.col("basis").rolling_mean(5) < pl.col("basis").rolling_median(REFERENCE_WINDOW)
    )


def us_semiconductor_momentum(series: pl.DataFrame, index: pl.DataFrame | None = None) -> pl.DataFrame:
    source = load("us_sox", "us_daily") if index is None else index
    momentum = source.sort("date").select(
        "date", (pl.col("close") / pl.col("close").shift(5) - 1).alias("move")
    )
    joined = series.select("date").sort("date").join_asof(momentum, on="date", strategy="backward")
    return long_when(joined, pl.col("move") > 0)


def foreign_spot_buying(series: pl.DataFrame, flows: pl.DataFrame | None = None) -> pl.DataFrame:
    source = load("spot_institutional", "spot_institutional") if flows is None else flows
    net = source.filter(pl.col("investor") == "Foreign_Investor").select(
        "date", (pl.col("buy") - pl.col("sell")).alias("net")
    )
    joined = series.select("date").join(net, on="date", how="left").sort("date")
    return long_when(joined, pl.col("net").rolling_sum(MONTH) > 0)


def margin_deleveraging(series: pl.DataFrame, balances: pl.DataFrame | None = None) -> pl.DataFrame:
    source = load("margin_balance", "margin_balance") if balances is None else balances
    margin = source.filter(pl.col("item") == "MarginPurchase").select("date", "balance")
    joined = series.select("date").join(margin, on="date", how="left").sort("date")
    return long_when(joined, pl.col("balance") < pl.col("balance").shift(MONTH))


def month_turn(series: pl.DataFrame) -> pl.DataFrame:
    month = pl.col("date").dt.truncate("1mo")
    days = series.select("date").sort("date")
    ranked = days.with_columns(
        pl.int_range(1, pl.len() + 1).over(month).alias("from_start"),
        (pl.len().over(month) - pl.int_range(pl.len()).over(month)).alias("from_end"),
    )
    held = (pl.col("from_end") == 1) | (pl.col("from_start") <= FIRST_DAYS_OF_MONTH)
    return long_when(ranked, held.shift(-1))


def average_of(*targets: pl.DataFrame) -> pl.DataFrame:
    combined = targets[0]
    for index, other in enumerate(targets[1:]):
        combined = combined.join(other.rename({"target": f"target_{index}"}), on="date", how="left")
    return combined.select("date", pl.mean_horizontal(pl.exclude("date")).alias("target"))


def foreign_and_basis(
    series: pl.DataFrame, positions: pl.DataFrame | None = None, spot: pl.DataFrame | None = None
) -> pl.DataFrame:
    foreign = foreign_position(series, positions)
    first_foreign_signal = foreign.filter(pl.col("target") > 0)["date"][0]
    combined = average_of(foreign, basis_discount(series, spot))
    return combined.filter(pl.col("date") >= first_foreign_signal)


SIGNALS: dict[str, Signal] = {
    "volatility_target": volatility_target,
    "foreign_position": foreign_position,
    "basis_discount": basis_discount,
    "foreign_and_basis": foreign_and_basis,
    "foreign_spot_buying": foreign_spot_buying,
    "margin_deleveraging": margin_deleveraging,
    "month_turn": month_turn,
    "us_semiconductor_momentum": us_semiconductor_momentum,
}
