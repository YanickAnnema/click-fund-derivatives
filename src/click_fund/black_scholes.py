"""Black-Scholes-Merton vanilla option pricing and analytic greeks.

Continuous dividend yield q; all rates continuously compounded; T in years.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _d1_d2(S: float, K: float, r: float, q: float, sigma: float, T: float):
    _validate(S, K, sigma, T)
    d1 = (np.log(S / K) + T * (r - q + 0.5 * sigma**2)) / (sigma * np.sqrt(T))
    return d1, d1 - sigma * np.sqrt(T)


def _validate(S: float, K: float, sigma: float, T: float) -> None:
    if S <= 0 or K <= 0:
        raise ValueError("Spot and strike must be positive.")
    if sigma <= 0 or T <= 0:
        raise ValueError("Volatility and maturity must be positive.")


def call_price(S: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    """European call price."""
    d1, d2 = _d1_d2(S, K, r, q, sigma, T)
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def put_price(S: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    """European put price."""
    d1, d2 = _d1_d2(S, K, r, q, sigma, T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def call_delta(S: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    """Analytic call delta (dPrice/dS)."""
    d1, _ = _d1_d2(S, K, r, q, sigma, T)
    return np.exp(-q * T) * norm.cdf(d1)


def put_delta(S: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    """Analytic put delta."""
    d1, _ = _d1_d2(S, K, r, q, sigma, T)
    return np.exp(-q * T) * (norm.cdf(d1) - 1.0)


def gamma(S: float, K: float, r: float, q: float, sigma: float, T: float) -> float:
    """Analytic gamma (identical for calls and puts)."""
    d1, _ = _d1_d2(S, K, r, q, sigma, T)
    return np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))
