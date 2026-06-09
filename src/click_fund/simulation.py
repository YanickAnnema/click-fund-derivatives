"""Monte Carlo engine: GBM paths, product pricing and delta-hedge backtest."""

from __future__ import annotations

import numpy as np

from .product import ClickFund

TRADING_DAYS = 250


def simulate_gbm_paths(
    S0: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    n_paths: int,
    steps_per_year: int = TRADING_DAYS,
    seed: int | None = None,
) -> np.ndarray:
    """Risk-neutral GBM paths, exact log-normal scheme (vectorised).

    Returns
    -------
    np.ndarray, shape (n_steps + 1, n_paths)
        Daily price paths including the initial value.
    """
    if n_paths < 1 or T <= 0:
        raise ValueError("Need n_paths >= 1 and T > 0.")
    rng = np.random.default_rng(seed)
    n_steps = int(round(T * steps_per_year))
    dt = T / n_steps
    shocks = rng.standard_normal((n_steps, n_paths))
    log_increments = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks
    log_paths = np.vstack([np.zeros(n_paths), np.cumsum(log_increments, axis=0)])
    return S0 * np.exp(log_paths)


def mc_price(
    product: ClickFund,
    S0: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    n_paths: int = 20_000,
    seed: int | None = 0,
) -> tuple[float, float]:
    """Monte Carlo product value and standard error.

    Note: discrete (daily) barrier monitoring slightly underestimates
    knock-in probabilities versus the continuous-monitoring closed form.
    """
    paths = simulate_gbm_paths(S0, r, q, sigma, T, n_paths, seed=seed)
    payoffs = np.array([product.payoff(paths[:, p]) for p in range(n_paths)])
    discounted = np.exp(-r * T) * payoffs
    return float(discounted.mean()), float(discounted.std(ddof=1) / np.sqrt(n_paths))


def delta_hedge_backtest(
    product: ClickFund,
    paths: np.ndarray,
    r: float,
    q: float,
    sigma: float,
    T: float,
    cost_bps: float = 0.0,
) -> np.ndarray:
    """Issuer-side delta hedge of the product's option ladder.

    The issuer is short the ladder; the hedge holds ``delta`` units of the
    underlying, rebalanced daily, with cash accruing at r. Returns the
    final hedging error per path (terminal cash + stock - option payoff);
    its dispersion measures residual (gamma/discretisation) risk.
    """
    n_steps, n_paths = paths.shape[0] - 1, paths.shape[1]
    dt = T / n_steps
    cost_rate = cost_bps / 10_000.0
    errors = np.empty(n_paths)
    for p in range(n_paths):
        path = paths[:, p]
        S = path[0]
        delta = product.delta(S, r, q, sigma, T)
        cash = product.option_value(S, r, q, sigma, T) - delta * S - abs(delta) * S * cost_rate
        for t in range(1, n_steps):
            S = path[t]
            tau = T - t * dt
            cash *= np.exp(r * dt)
            new_delta = product.delta(S, r, q, sigma, tau)
            trade = new_delta - delta
            cash -= trade * S + abs(trade) * S * cost_rate
            delta = new_delta
        cash *= np.exp(r * dt)
        terminal = path[-1]
        option_payoff = product.payoff(path) - product.notional
        errors[p] = cash + delta * terminal - option_payoff
    return errors
