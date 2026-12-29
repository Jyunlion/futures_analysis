from collections.abc import Callable

import polars as pl

from futures_research.dataset import load

TARGET_VOLATILITY = 0.15
VOLATILITY_WINDOW = 20
MAX_LEVERAGE = 2.0
REFERENCE_WINDOW = 60
MONTH = 20
FIRST_DAYS_OF_MONTH = 3
YEAR = 252
PANIC_QUANTILE = 0.8
REVENUE_DEADLINE = 10
SHARES_PER_RECEIPT = 5
WINTER_STARTS = 11
WINTER_ENDS = 4
DIVIDEND_YEARS = 3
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


def retail_positioning(
    series: pl.DataFrame, positions: pl.DataFrame | None = None, contracts: pl.DataFrame | None = None
) -> pl.DataFrame:
    institutions = load("mtx_institutional", "futures_institutional") if positions is None else positions
    bars = load("mtx_daily", "futures_daily") if contracts is None else contracts
    net = institutions.group_by("date").agg(
        (pl.col("long_open_interest") - pl.col("short_open_interest")).sum().alias("institutional")
    )
    outstanding = (
        bars.filter(pl.col("session") == "position", ~pl.col("contract_month").str.contains("/"))
        .group_by("date")
        .agg(pl.col("open_interest").sum().alias("outstanding"))
    )
    joined = (
        series.select("date")
        .join(net, on="date", how="left")
        .join(outstanding, on="date", how="left")
        .sort("date")
        .with_columns((-pl.col("institutional") / pl.col("outstanding")).alias("retail"))
    )
    return long_when(joined, pl.col("retail") < pl.col("retail").rolling_mean(REFERENCE_WINDOW))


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


def expected_dividend_yield(
    days: pl.DataFrame, spot: pl.DataFrame, total_return: pl.DataFrame
) -> pl.DataFrame:
    index = (
        spot.select("date", pl.col("close").alias("spot"))
        .join(total_return.select("date", pl.col("price").alias("total")), on="date")
        .sort("date")
        .select("date", (pl.col("total") / pl.col("spot")).log().alias("paid"))
    )
    month_start = pl.col("contract_month").str.to_date("%Y%m")
    first_wednesday = month_start + pl.duration(days=(3 - month_start.dt.weekday().cast(pl.Int32)) % 7)
    frame = days.with_columns((first_wednesday + pl.duration(days=14)).alias("expiry")).sort("date")
    yields = []
    for year in range(1, DIVIDEND_YEARS + 1):
        for edge in ("date", "expiry"):
            name = f"{edge}_{year}"
            lookup = frame.select("date", pl.col(edge).dt.offset_by(f"-{year}y").alias("past")).sort("past")
            found = lookup.join_asof(
                index.rename({"date": "past", "paid": name}), on="past", strategy="backward"
            )
            frame = frame.join(found.select("date", name), on="date", how="left")
        yields.append(pl.col(f"expiry_{year}") - pl.col(f"date_{year}"))
    return frame.select(
        "date", (pl.sum_horizontal(yields, ignore_nulls=False) / DIVIDEND_YEARS).alias("dividend")
    )


def dividend_adjusted_basis(
    series: pl.DataFrame, spot: pl.DataFrame | None = None, total_return: pl.DataFrame | None = None
) -> pl.DataFrame:
    index = load("taiex_daily", "stock_daily") if spot is None else spot
    total = load("taiex_total_return", "total_return") if total_return is None else total_return
    days = series.select("date", "contract_month", "mark")
    joined = (
        days.join(index.select("date", pl.col("close").alias("spot")), on="date", how="left")
        .join(expected_dividend_yield(days, index, total), on="date", how="left")
        .sort("date")
        .with_columns((pl.col("mark") / pl.col("spot") - 1 + pl.col("dividend")).alias("basis"))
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


def put_call_open_interest(series: pl.DataFrame, totals: pl.DataFrame | None = None) -> pl.DataFrame:
    source = load("put_call_ratio", "put_call_ratio") if totals is None else totals
    ratio = source.select("date", (pl.col("put_open_interest") / pl.col("call_open_interest")).alias("ratio"))
    joined = series.select("date").join(ratio, on="date", how="left").sort("date")
    return long_when(joined, pl.col("ratio") > pl.col("ratio").rolling_mean(REFERENCE_WINDOW))


def panic_rebound(series: pl.DataFrame) -> pl.DataFrame:
    measured = series.sort("date").with_columns(
        pl.col("return").rolling_std(VOLATILITY_WINDOW).alias("volatility")
    )
    return long_when(
        measured,
        pl.col("volatility") > pl.col("volatility").rolling_quantile(PANIC_QUANTILE, "linear", YEAR),
    )


def exchange_rate(quotes: pl.DataFrame) -> pl.DataFrame:
    return (
        quotes.filter(pl.col("spot_buy") > 0, pl.col("spot_sell") > 0)
        .select("date", ((pl.col("spot_buy") + pl.col("spot_sell")) / 2).alias("rate"))
        .sort("date")
    )


def strong_currency(series: pl.DataFrame, quotes: pl.DataFrame | None = None) -> pl.DataFrame:
    source = load("usd_twd", "exchange_rate") if quotes is None else quotes
    joined = (
        series.select("date").sort("date").join_asof(exchange_rate(source), on="date", strategy="backward")
    )
    return long_when(joined, pl.col("rate") < pl.col("rate").shift(MONTH))


def revenue_acceleration(series: pl.DataFrame, revenue: pl.DataFrame | None = None) -> pl.DataFrame:
    source = load("tsmc_revenue", "month_revenue") if revenue is None else revenue
    quarter = pl.col("revenue").rolling_sum(3)
    growth = source.sort("date").select(
        (pl.col("date") + pl.duration(days=REVENUE_DEADLINE - 1)).alias("date"),
        (quarter / quarter.shift(12) - 1).alias("growth"),
    )
    accelerating = growth.select("date", (pl.col("growth") > pl.col("growth").shift(3)).alias("accelerating"))
    joined = series.select("date").sort("date").join_asof(accelerating, on="date", strategy="backward")
    return long_when(joined, pl.col("accelerating"))


def depositary_premium(
    series: pl.DataFrame,
    receipts: pl.DataFrame | None = None,
    local: pl.DataFrame | None = None,
    quotes: pl.DataFrame | None = None,
) -> pl.DataFrame:
    receipt = load("us_tsm", "us_daily") if receipts is None else receipts
    shares = load("tsmc_daily", "stock_daily") if local is None else local
    rate = exchange_rate(load("usd_twd", "exchange_rate") if quotes is None else quotes)
    joined = series.select("date").sort("date")
    for source, name in ((receipt, "receipt"), (shares, "share"), (rate, "rate")):
        prices = source.sort("date").select("date", pl.col("rate" if name == "rate" else "close").alias(name))
        joined = joined.join_asof(prices, on="date", strategy="backward")
    premium = pl.col("receipt") * pl.col("rate") / SHARES_PER_RECEIPT / pl.col("share") - 1
    measured = joined.with_columns(premium.alias("premium"))
    return long_when(
        measured,
        pl.col("premium").rolling_mean(5) > pl.col("premium").rolling_median(REFERENCE_WINDOW),
    )


def winter_half(series: pl.DataFrame) -> pl.DataFrame:
    days = series.select("date").sort("date")
    next_month = pl.col("date").shift(-1).dt.month()
    return long_when(days, (next_month >= WINTER_STARTS) | (next_month <= WINTER_ENDS))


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


def equal_weight(targets: list[pl.DataFrame]) -> pl.DataFrame:
    combined = targets[0].select("date")
    for index, target in enumerate(targets):
        first_signal = target.filter(pl.col("target") > 0)["date"].min()
        started = target.filter(pl.col("date") >= first_signal).rename({"target": f"target_{index}"})
        combined = combined.join(started, on="date", how="left")
    votes = pl.exclude("date")
    return (
        combined.filter(pl.sum_horizontal(votes.is_not_null()) * 2 >= len(targets))
        .select("date", pl.mean_horizontal(votes).alias("target"))
        .sort("date")
    )


def all_signals(series: pl.DataFrame) -> pl.DataFrame:
    return equal_weight([signal(series) for signal in COMBINED_SIGNALS])


COMBINED_SIGNALS: tuple[Signal, ...] = (
    foreign_position,
    basis_discount,
    us_semiconductor_momentum,
    foreign_spot_buying,
    put_call_open_interest,
    margin_deleveraging,
    panic_rebound,
    month_turn,
    strong_currency,
    revenue_acceleration,
)

SIGNALS: dict[str, Signal] = {
    "all_signals": all_signals,
    "winter_half": winter_half,
    "volatility_target": volatility_target,
    "foreign_position": foreign_position,
    "basis_discount": basis_discount,
    "depositary_premium": depositary_premium,
    "dividend_adjusted_basis": dividend_adjusted_basis,
    "foreign_and_basis": foreign_and_basis,
    "foreign_spot_buying": foreign_spot_buying,
    "margin_deleveraging": margin_deleveraging,
    "month_turn": month_turn,
    "panic_rebound": panic_rebound,
    "put_call_open_interest": put_call_open_interest,
    "retail_positioning": retail_positioning,
    "revenue_acceleration": revenue_acceleration,
    "strong_currency": strong_currency,
    "us_semiconductor_momentum": us_semiconductor_momentum,
}
