"""Pricing and hedging of capital-protected click funds (barrier ladders)."""

from .barrier import down_and_in_call, fd_delta, fd_gamma, up_and_in_put
from .black_scholes import call_delta, call_price, gamma, put_delta, put_price
from .product import ClickFund, Leg
from .simulation import delta_hedge_backtest, mc_price, simulate_gbm_paths

__all__ = [
    "ClickFund",
    "Leg",
    "call_delta",
    "call_price",
    "delta_hedge_backtest",
    "down_and_in_call",
    "fd_delta",
    "fd_gamma",
    "gamma",
    "mc_price",
    "put_delta",
    "put_price",
    "simulate_gbm_paths",
    "up_and_in_put",
]
