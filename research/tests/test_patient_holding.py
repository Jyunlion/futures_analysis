from datetime import date

import polars as pl
import pytest

from futures_research.patient_holding import (
    Holding,
    capped_weights,
    drift_weights,
    growth_path,
    patient_holdings,
)
from futures_research.revenue_hedged import EXPOSURE


def basket(names: list[str], returns: list[float]) -> pl.DataFrame:
    count = len(names)
    return pl.DataFrame(
        {
            "stock_id": names,
            "return": returns,
            "buy_cost": [0.002] * count,
            "sell_cost": [0.005] * count,
        }
    )


def test_kept_stocks_drift_and_only_the_replacement_is_traded() -> None:
    first, second = patient_holdings(
        [basket(["a", "b"], [0.5, 0.0]), basket(["a", "c"], [0.0, 0.0])], drift_weights
    )
    half = EXPOSURE / 2
    equity = 1 + half * 0.5
    kept, sold = half * 1.5 / equity, half / equity
    assert first.cost == pytest.approx(EXPOSURE * 0.002)
    assert second.weights == pytest.approx({"a": kept, "c": EXPOSURE - kept})
    assert second.cost == pytest.approx(sold * 0.005 + (EXPOSURE - kept) * 0.002 + EXPOSURE * 0.005)


def test_nothing_is_bought_or_trimmed_when_kept_stocks_already_fill_the_account() -> None:
    _, second = patient_holdings(
        [basket(["a", "b"], [1.0, 0.0]), basket(["a", "c"], [0.0, 0.0])], drift_weights
    )
    assert second.weights["a"] == pytest.approx(0.4 * 2 / 1.4)
    _, full = patient_holdings([basket(["a"], [1.0]), basket(["a", "c"], [0.0, 0.0])], drift_weights)
    assert full.weights["a"] == pytest.approx(EXPOSURE * 2 / 1.8)
    assert full.weights["c"] == 0.0


def test_growth_uses_weights_and_charges_cost_on_entry() -> None:
    values = pl.DataFrame({"date": [date(2010, 1, 1), date(2010, 1, 2)], "a": [1.1, 1.1], "b": [1.0, 0.5]})
    path = growth_path(values, Holding({"a": 0.6, "b": 0.2}, 0.01), 0.01)
    assert path["growth"].to_list() == pytest.approx([1.06 * 0.99, 0.96 / 1.06])


def test_capped_weights_fund_new_stocks_and_trim_only_large_positions() -> None:
    weights = capped_weights({"a": 0.5, "b": 0.1, "c": 0.1}, ["d"])
    assert weights["d"] == pytest.approx(0.2)
    assert weights["a"] / weights["b"] == pytest.approx(4.0)
    assert sum(weights.values()) == pytest.approx(EXPOSURE)


def test_capped_weights_keep_cash_when_holdings_have_shrunk() -> None:
    assert capped_weights({"a": 0.1}, ["b"]) == pytest.approx({"a": 0.1, "b": 0.4})
