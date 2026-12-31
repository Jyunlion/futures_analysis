import json

import numpy as np

from futures_research.outcomes import LONG_HORIZON_YEARS, TRADING_DAYS, simulate

SEED = 20261229
PATHS = 10_000
SHARPES = (0.0, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0)
VOLATILITIES = tuple(level / 50 for level in range(4, 26))


def five_years(sharpe: float, volatility: float, noise: np.ndarray) -> dict[str, float]:
    daily = sharpe * volatility / TRADING_DAYS + volatility / TRADING_DAYS**0.5 * noise
    return {
        "sharpe": sharpe,
        "volatility": volatility,
        **simulate(np.maximum(daily, -0.99)),
    }


def best_volatility(sharpe: float, noise: np.ndarray) -> dict[str, float]:
    return max(
        (five_years(sharpe, volatility, noise) for volatility in VOLATILITIES),
        key=lambda odds: odds["p_goal"],
    )


def main() -> None:
    days = LONG_HORIZON_YEARS * TRADING_DAYS
    noise = np.random.default_rng(SEED).standard_normal((PATHS, days), dtype=np.float32)
    print(json.dumps([best_volatility(sharpe, noise) for sharpe in SHARPES], indent=2))


if __name__ == "__main__":
    main()
