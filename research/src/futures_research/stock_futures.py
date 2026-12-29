import json

import polars as pl

from futures_research.dataset import load_partitions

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


def main() -> None:
    bars = load_partitions("stock_futures_daily", "futures_daily", pl.col("session") == "position")
    months = tradable_by_month(front_month(bars))
    audited = months.filter(pl.col("month") >= AUDIT_FROM)
    enough = audited["tradable"].min()
    print(months.gather_every(6).write_csv())
    print(
        json.dumps({"fewest_tradable": enough, "passes": isinstance(enough, int) and enough >= MIN_CONTRACTS})
    )


if __name__ == "__main__":
    main()
