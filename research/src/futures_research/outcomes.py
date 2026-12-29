import numpy as np

TRADING_DAYS = 247


def summarize(final: np.ndarray, touched: np.ndarray, stopped: np.ndarray) -> dict[str, float]:
    return {
        "p_triple": float((final >= 3.0).mean()),
        "p_touch_triple": float(touched.mean()),
        "p_stop": float(stopped.mean()),
        "median": float(np.median(final)),
        "worst_decile": float(np.quantile(final, 0.1)),
    }


def simulate_year(returns: np.ndarray, max_drawdown: float = 0.5) -> dict[str, float]:
    equity = np.cumprod(1 + returns, axis=1)
    peak = np.maximum.accumulate(np.maximum(equity, 1.0), axis=1)
    breached = equity <= peak * (1 - max_drawdown)
    stopped = breached.any(axis=1)
    first = np.where(stopped, breached.argmax(axis=1), returns.shape[1] - 1)
    final = equity[np.arange(len(equity)), first]
    alive = np.arange(returns.shape[1]) <= first[:, None]
    touched = ((equity >= 3.0) & alive).any(axis=1)
    return summarize(final, touched, stopped)


def block_bootstrap(
    returns: np.ndarray, samples: int = 20_000, mean_block: int = 20, seed: int = 20261229
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(returns)
    restart = rng.random((samples, TRADING_DAYS)) < 1 / mean_block
    restart[:, 0] = True
    starts = rng.integers(0, n, (samples, TRADING_DAYS))
    steps = np.arange(TRADING_DAYS)
    last_restart = np.maximum.accumulate(np.where(restart, steps, 0), axis=1)
    index = (np.take_along_axis(starts, last_restart, axis=1) + steps - last_restart) % n
    return np.asarray(returns[index])


def required_edge(
    sharpe: float, volatility: float, samples: int = 20_000, seed: int = 20261229
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    daily = volatility / np.sqrt(TRADING_DAYS)
    noise = rng.standard_normal((samples, TRADING_DAYS))
    return simulate_year(np.maximum(sharpe * volatility / TRADING_DAYS + daily * noise, -0.99))
