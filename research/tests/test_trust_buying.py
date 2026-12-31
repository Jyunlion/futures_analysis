from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from futures_research.trend_hedge import Legs
from futures_research.trust_buying import WINDOW, improvement, trust_share, with_trust_score

START = date(2010, 5, 1)
DAYS = [START + timedelta(days=number) for number in range(WINDOW + 2)]
DECIDED = DAYS[WINDOW]
CALENDAR = pl.DataFrame({"month": [START], "decided": [DECIDED]})


def prices(stock: str) -> pl.DataFrame:
    return pl.DataFrame({"stock_id": [stock] * len(DAYS), "date": DAYS, "volume": [100] * len(DAYS)})


def flows(stock: str, days: list[date], investor: str, buy: int, sell: int = 0) -> pl.DataFrame:
    count = len(days)
    return pl.DataFrame(
        {
            "date": days,
            "stock_id": [stock] * count,
            "investor": [investor] * count,
            "buy": [buy] * count,
            "sell": [sell] * count,
        }
    )


def test_share_covers_twenty_days_up_to_the_decision_and_only_the_trust() -> None:
    institutional = pl.concat(
        [
            flows("a", [DAYS[0]], "Investment_Trust", 900),
            flows("a", [DAYS[1]], "Investment_Trust", 50, 10),
            flows("a", [DECIDED], "Investment_Trust", 60),
            flows("a", [DECIDED], "Foreign_Investor", 700),
            flows("a", [DAYS[WINDOW + 1]], "Investment_Trust", 800),
        ]
    )
    assert trust_share(prices("a"), institutional, CALENDAR)["trust"].to_list() == pytest.approx(
        [100 / (WINDOW * 100)]
    )


def test_quiet_trust_counts_as_zero_but_uncovered_stocks_are_left_out() -> None:
    institutional = pl.concat(
        [
            flows("quiet", [DAYS[0]], "Foreign_Investor", 5),
            flows("late", [DAYS[2]], "Investment_Trust", 5),
        ]
    )
    three = pl.concat([prices("quiet"), prices("late"), prices("never")])
    measured = trust_share(three, institutional, CALENDAR)
    assert measured.select("stock_id", "trust").rows() == [("quiet", 0.0)]


def test_three_ranks_count_equally() -> None:
    names = {"month": [START] * 2, "stock_id": ["a", "b"]}
    scored = with_trust_score(
        pl.DataFrame({**names, "surprise": [1.0, 2.0]}),
        pl.DataFrame({**names, "trust": [0.3, 0.1]}),
        pl.DataFrame({**names, "volatility": [0.2, 0.1]}),
    )
    assert scored["three_way"].to_list() == pytest.approx([(0.5 + 0.5 + 1.0) / 3, (1.0 + 1.0 + 0.5) / 3])


def test_gain_is_measured_against_the_same_stocks() -> None:
    flat = np.tile([-0.01, 0.01], 200)
    better = flat + 0.001
    days = pl.Series([START + timedelta(days=number) for number in range(400)])

    def legs(stock: np.ndarray) -> Legs:
        return Legs(days, stock, stock, flat, flat, np.arange(400) % 40 < 20, 0.0002)

    assert all(improvement(legs(better), legs(flat)).values())
    assert not improvement(legs(better), legs(better))["beats_same_stocks_without_trust"]
