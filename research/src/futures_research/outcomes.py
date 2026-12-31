import numpy as np

TRADING_DAYS = 247
GOAL_ANNUAL_RETURN = 0.15
MAX_DRAWDOWN = 0.35
LONG_HORIZON_YEARS = 5


def summarize(final: np.ndarray, stopped: np.ndarray, years: float = 1.0) -> dict[str, float]:
    return {
        "p_goal": float(((final >= (1 + GOAL_ANNUAL_RETURN) ** years) & ~stopped).mean()),
        "p_loss": float((final < 1.0).mean()),
        "p_stop": float(stopped.mean()),
        "median": float(np.median(final)),
        "worst_decile": float(np.quantile(final, 0.1)),
    }


def simulate(returns: np.ndarray, max_drawdown: float = MAX_DRAWDOWN) -> dict[str, float]:
    equity = np.cumprod(1 + returns, axis=1)
    peak = np.maximum.accumulate(np.maximum(equity, 1.0), axis=1)
    breached = equity <= peak * (1 - max_drawdown)
    stopped = breached.any(axis=1)
    last = np.where(stopped, breached.argmax(axis=1), returns.shape[1] - 1)
    return summarize(equity[np.arange(len(equity)), last], stopped, returns.shape[1] / TRADING_DAYS)


def block_bootstrap(
    returns: np.ndarray, samples: int = 20_000, mean_block: int = 20, seed: int = 20261229, years: int = 1
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(returns)
    days = years * TRADING_DAYS
    restart = rng.random((samples, days)) < 1 / mean_block
    restart[:, 0] = True
    starts = rng.integers(0, n, (samples, days))
    steps = np.arange(days)
    last_restart = np.maximum.accumulate(np.where(restart, steps, 0), axis=1)
    index = (np.take_along_axis(starts, last_restart, axis=1) + steps - last_restart) % n
    return np.asarray(returns[index])


def bootstrap_outcomes(returns: np.ndarray) -> dict[str, dict[str, float]]:
    return {
        "one_year": simulate(block_bootstrap(returns)),
        "five_years": simulate(block_bootstrap(returns, samples=5_000, years=LONG_HORIZON_YEARS)),
    }
