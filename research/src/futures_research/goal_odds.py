import json

import numpy as np

SEED = 20261229
PATHS = 40_000
DAYS = 247
GOAL = 3.0
MAX_DRAWDOWN = 0.5
SHARPES = (0.0, 0.5, 1.0, 1.2, 1.5, 2.0, 3.0)
VOLATILITIES = tuple(level / 10 for level in range(2, 17))


def one_year(sharpe: float, volatility: float, noise: np.ndarray) -> dict[str, float]:
    days = noise.shape[1]
    daily = sharpe * volatility / days + volatility / days**0.5 * noise
    wealth = np.cumprod(1 + np.clip(daily, -0.99, None), axis=1)
    peak = np.maximum(np.maximum.accumulate(wealth, axis=1), 1.0)
    breached = wealth <= (1 - MAX_DRAWDOWN) * peak
    stopped = breached.any(axis=1)
    last_day = np.where(stopped, breached.argmax(axis=1), days - 1)
    final = wealth[np.arange(len(wealth)), last_day]
    return {
        "sharpe": sharpe,
        "volatility": volatility,
        "p_triple": float((final >= GOAL).mean()),
        "p_stop": float(stopped.mean()),
        "median": float(np.median(final)),
        "worst_decile": float(np.quantile(final, 0.1)),
    }


def best_leverage(sharpe: float, noise: np.ndarray) -> dict[str, float]:
    return max(
        (one_year(sharpe, volatility, noise) for volatility in VOLATILITIES),
        key=lambda odds: odds["p_triple"],
    )


def main() -> None:
    noise = np.random.default_rng(SEED).standard_normal((PATHS, DAYS))
    print(json.dumps([best_leverage(sharpe, noise) for sharpe in SHARPES], indent=2))


if __name__ == "__main__":
    main()
