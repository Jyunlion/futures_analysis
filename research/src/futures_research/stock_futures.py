import json

import polars as pl

from futures_research.dataset import load_partitions
from futures_research.paths import CONFIG

MIN_VOLUME = 100
VOLUME_WINDOW = 20
MIN_CONTRACTS = 50
AUDIT_FROM = "2012-01"


def front_month(bars: pl.DataFrame) -> pl.DataFrame:
    return (
        bars.filter(pl.col("contract_month").str.contains(r"^\d{6}$"), pl.col("session") == "position")
        .sort("futures_id", "date", "contract_month")
        .group_by("futures_id", "date", maintain_order=True)
        .first()
    )


def tradable_by_month(front: pl.DataFrame) -> pl.DataFrame:
    liquid = front.sort("futures_id", "date").with_columns(
        pl.col("volume").rolling_median(VOLUME_WINDOW).over("futures_id").alias("typical_volume")
    )
    return (
        liquid.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("month"))
        .group_by("month", "futures_id")
        .agg(pl.col("typical_volume").last())
        .group_by("month")
        .agg(
            pl.len().alias("listed"),
            (pl.col("typical_volume") >= MIN_VOLUME).fill_null(False).sum().alias("tradable"),
        )
        .sort("month")
    )


def load_stock_futures() -> pl.DataFrame:
    underlyings = pl.DataFrame(json.loads((CONFIG / "stock_futures_underlyings.json").read_text()))
    ordinary = (pl.col("session") == "position") & pl.col("contract_month").str.contains(r"^\d{6}$")
    return load_partitions(
        "futures_market",
        "futures_market",
        ordinary & pl.col("futures_id").is_in(underlyings["code"].to_list()),
    ).join(underlyings.select(pl.col("code").alias("futures_id"), "stock_id"), on="futures_id")


def quoted_half_spread(front: pl.DataFrame) -> pl.DataFrame:
    bid, ask = pl.col("best_bid"), pl.col("best_ask")
    return (
        front.filter(bid > 0, ask > bid, pl.col("volume") >= MIN_VOLUME)
        .group_by(pl.col("date").dt.year().alias("year"))
        .agg(
            ((ask - bid) / (ask + bid)).median().alias("median"),
            ((ask - bid) / (ask + bid)).quantile(0.9).alias("worst_tenth"),
        )
        .sort("year")
    )


def main() -> None:
    front = front_month(load_stock_futures())
    months = tradable_by_month(front)
    fewest = months.filter(pl.col("month") >= AUDIT_FROM)["tradable"].to_list()
    report = {
        "fewest_tradable": min(fewest),
        "passes": min(fewest) >= MIN_CONTRACTS,
        "months": months.rows(),
        "quoted_half_spread": quoted_half_spread(front).rows(),
    }
    print(json.dumps(report))


if __name__ == "__main__":
    main()
