from datetime import date, timedelta

import polars as pl
import pytest

from futures_research.revenue_low_volatility import MIN_DAYS, past_volatility, with_scores

START = date(2010, 1, 1)
NO_FACTORS = pl.DataFrame(schema={"stock_id": pl.String, "date": pl.Date, "factor": pl.Float64})


def closes(values: list[float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "stock_id": ["1101"] * len(values),
            "date": [START + timedelta(days=number) for number in range(len(values))],
            "close": values,
        }
    )


def decided_on(day: int) -> pl.DataFrame:
    return pl.DataFrame({"month": [START], "decided": [START + timedelta(days=day)]})


def test_volatility_ignores_prices_after_the_decision() -> None:
    values = [100.0 + number % 2 for number in range(MIN_DAYS + 20)]
    changed = values[: MIN_DAYS + 5] + [150.0] * 15
    calendar = decided_on(MIN_DAYS + 4)
    assert past_volatility(closes(values), NO_FACTORS, calendar).equals(
        past_volatility(closes(changed), NO_FACTORS, calendar)
    )


def test_volatility_needs_enough_history() -> None:
    values = [100.0 + number % 2 for number in range(MIN_DAYS + 20)]
    assert past_volatility(closes(values), NO_FACTORS, decided_on(MIN_DAYS - 1)).is_empty()


def test_dividend_drop_is_not_volatility() -> None:
    values = [100.0] * 150 + [95.0] * 100
    factors = pl.DataFrame(
        {"stock_id": ["1101"], "date": [START + timedelta(days=150)], "factor": [100.0 / 95.0]}
    )
    measured = past_volatility(closes(values), factors, decided_on(240))["volatility"].item()
    assert measured == pytest.approx(0.0, abs=1e-9)


def test_score_averages_both_ranks_and_prefers_calm_stocks() -> None:
    table = pl.DataFrame({"month": [START] * 2, "stock_id": ["a", "b"], "surprise": [1.0, 2.0]})
    volatility = pl.DataFrame({"month": [START] * 2, "stock_id": ["a", "b"], "volatility": [0.01, 0.03]})
    scored = with_scores(table, volatility)
    assert scored["calmness"].to_list() == [1.0, 0.5]
    assert scored["blended"].to_list() == [0.75, 0.75]
