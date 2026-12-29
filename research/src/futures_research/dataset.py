import json
import os
from datetime import date
from pathlib import Path

import polars as pl

from futures_research.paths import BRONZE, CONTRACTS, SPLITS

POLARS_TYPES = {"string": pl.String, "float64": pl.Float64, "int64": pl.Int64}


class ContractError(ValueError):
    pass


def check_contract(frame: pl.DataFrame, contract_name: str, contracts: Path = CONTRACTS) -> pl.DataFrame:
    contract = json.loads((contracts / f"{contract_name}.json").read_text())
    expected = {column["name"]: POLARS_TYPES[column["type"]] for column in contract["columns"]}
    if dict(frame.schema) != expected:
        raise ContractError(f"{contract_name}: schema {frame.schema} differs from {expected}")
    if frame.null_count().sum_horizontal().item() > 0:
        raise ContractError(f"{contract_name}: null values found")
    if frame.select(contract["key"]).is_duplicated().any():
        raise ContractError(f"{contract_name}: duplicate key {contract['key']}")
    return frame.with_columns(pl.col("date").str.to_date("%Y-%m-%d", strict=True)).sort(contract["key"])


def split_bounds(name: str) -> tuple[date, date]:
    start, end = json.loads(SPLITS.read_text())[name]
    return date.fromisoformat(start), date.fromisoformat(end)


def final_test_unlocked() -> bool:
    return os.environ.get("UNLOCK_FINAL_TEST") == "yes"


def load(name: str, contract_name: str, bronze: Path = BRONZE) -> pl.DataFrame:
    frame = check_contract(pl.read_parquet(bronze / f"{name}.parquet"), contract_name)
    if final_test_unlocked():
        return frame
    return frame.filter(pl.col("date") < split_bounds("final_test")[0])


def load_partitions(name: str, contract_name: str, keep: pl.Expr, bronze: Path = BRONZE) -> pl.DataFrame:
    end = None if final_test_unlocked() else f"{split_bounds('final_test')[0]}"
    allowed = keep if end is None else keep & (pl.col("date") < end)
    frames = [pl.read_parquet(path).filter(allowed) for path in sorted((bronze / name).rglob("*.parquet"))]
    return check_contract(pl.concat(frames), contract_name)


def repair_ranges(bars: pl.DataFrame) -> pl.DataFrame:
    low = pl.when(pl.col("low") > 0).then("low").otherwise("open")
    return bars.with_columns(
        pl.max_horizontal("high", "open", "close").alias("high"),
        pl.min_horizontal(low, "open", "close").alias("low"),
    )


def load_futures(name: str = "tx_daily", bronze: Path = BRONZE) -> pl.DataFrame:
    return repair_ranges(
        load(name, "futures_daily", bronze)
        .filter(pl.col("contract_month").str.contains(r"^\d{6}$"))
        .filter(pl.col("session").is_in(["position", "after_market"]))
    )
