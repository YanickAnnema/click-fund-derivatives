"""Closed-form knock-in barrier options (continuous monitoring).

Formulas follow Hull, *Options, Futures and Other Derivatives* (Ch. on
exotic options), as used in the original notebooks:

- up-and-in put, valid for barrier B >= strike K,
- down-and-in call, valid for barrier B <= strike K.

These are the exact cases needed for the click-fund replication, where
strikes sit at the click (barrier) levels. Once the barrier has been
touched (S beyond B at valuation time) the option is a vanilla.

Greeks are computed by central finite differences on the price functions,
replacing long hand-derived delta/gamma expressions that are easy to get
subtly wrong. Tests validate the FD greeks against analytic Black-Scholes
greeks in the vanilla limit.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .black_scholes import call_price, put_price, _validate


def up_and_in_put(S, K, B, r, q, sigma, T) -> float:
    """Up-and-in European put (B >= K, continuous monitoring).

    Parameters
    ----------
    S, K, B : float
        Spot, strike, knock-in barrier (B above spot for an unhit barrier).
    r, q, sigma, T : float
        Rate, dividend yield, volatility, maturity (years).

    Raises
    ------
    ValueError
        If B < K (formula not valid in that regime) or invalid inputs.
    """
    _validate(S, K, sigma, T)
    if B < K:
        raise ValueError(f"up_and_in_put requires B >= K (got B={B}, K={K}).")
    if S >= B:  # barrier already hit -> vanilla put
        return put_price(S, K, r, q, sigma, T)
    lam = (r - q + 0.5 * sigma**2) / sigma**2
    y = np.log(B**2 / (S * K)) / (sigma * np.sqrt(T)) + lam * sigma * np.sqrt(T)
    return K * np.exp(-r * T) * (B / S) ** (2 * lam - 2) * norm.cdf(
        -y + sigma * np.sqrt(T)
    ) - S * np.exp(-q * T) * (B / S) ** (2 * lam) * norm.cdf(-y)


def down_and_in_call(S, K, B, r, q, sigma, T) -> float:
    """Down-and-in European call (B <= K, continuous monitoring).

    See :func:`up_and_in_put` for parameter conventions.
    """
    _validate(S, K, sigma, T)
    if B > K:
        raise ValueError(f"down_and_in_call requires B <= K (got B={B}, K={K}).")
    if S <= B:  # barrier already hit -> vanilla call
        return call_price(S, K, r, q, sigma, T)
    lam = (r - q + 0.5 * sigma**2) / sigma**2
    y = np.log(B**2 / (S * K)) / (sigma * np.sqrt(T)) + lam * sigma * np.sqrt(T)
    return S * np.exp(-q * T) * (B / S) ** (2 * lam) * norm.cdf(y) - K * np.exp(
        -r * T
    ) * (B / S) ** (2 * lam - 2) * norm.cdf(y - sigma * np.sqrt(T))


def fd_delta(price_fn, S: float, *args, rel_step: float = 1e-4) -> float:
    """Central-difference delta of any price function ``f(S, *args)``."""
    h = S * rel_step
    return (price_fn(S + h, *args) - price_fn(S - h, *args)) / (2 * h)


def fd_gamma(price_fn, S: float, *args, rel_step: float = 1e-4) -> float:
    """Central-difference gamma of any price function ``f(S, *args)``."""
    h = S * rel_step
    return (price_fn(S + h, *args) - 2 * price_fn(S, *args) + price_fn(S - h, *args)) / h**2
