"""The click fund as a portfolio of barrier-option legs plus a zero bond.

A "click fund" is a retail structured product that locks in ("clicks")
gains when the underlying index reaches predefined levels: once a level is
touched, the corresponding payout can no longer be lost. The issuer
replicates this with a ladder of knock-in barrier options:

- for each up-click level L_k: long an up-and-in put with K = B = L_k and
  short an up-and-in put with K = L_k, B = L_(k+1). Summed over the
  ladder, the options pay (L* - S_T)+ at maturity, where L* is the highest
  click level touched: the investor's effective exit level is floored at
  the best click reached;
- analogously with down-and-in calls for products that also click on the
  downside;
- a zero-coupon bond returns the notional at maturity.

The original notebooks also quantified the gap between this replication
and the discrete "locked gains" retail payoff; see the README.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .barrier import down_and_in_call, fd_delta, fd_gamma, up_and_in_put
from .black_scholes import call_price, put_price


@dataclass(frozen=True)
class Leg:
    """One option leg of the replication.

    Attributes
    ----------
    kind : "up_in_put" | "down_in_call" | "put" | "call"
        Option type (vanillas allowed for already-knocked legs).
    position : float
        Signed quantity (+ long, - short).
    strike : float
    barrier : float or None
        Knock-in level; None for vanilla legs.
    """

    kind: Literal["up_in_put", "down_in_call", "put", "call"]
    position: float
    strike: float
    barrier: float | None = None

    def price(self, S: float, r: float, q: float, sigma: float, T: float) -> float:
        """Signed present value of the leg."""
        if self.kind == "up_in_put":
            p = up_and_in_put(S, self.strike, self.barrier, r, q, sigma, T)
        elif self.kind == "down_in_call":
            p = down_and_in_call(S, self.strike, self.barrier, r, q, sigma, T)
        elif self.kind == "put":
            p = put_price(S, self.strike, r, q, sigma, T)
        elif self.kind == "call":
            p = call_price(S, self.strike, r, q, sigma, T)
        else:
            raise ValueError(f"Unknown leg kind '{self.kind}'.")
        return self.position * p

    def payoff(self, path: np.ndarray) -> float:
        """Signed payoff at maturity given a full price path (for MC)."""
        terminal = path[-1]
        if self.kind == "up_in_put":
            knocked = path.max() >= self.barrier
            return self.position * max(self.strike - terminal, 0.0) * knocked
        if self.kind == "down_in_call":
            knocked = path.min() <= self.barrier
            return self.position * max(terminal - self.strike, 0.0) * knocked
        if self.kind == "put":
            return self.position * max(self.strike - terminal, 0.0)
        return self.position * max(terminal - self.strike, 0.0)


@dataclass
class ClickFund:
    """Capital-protected click fund: zero-coupon bond + option ladder.

    Parameters
    ----------
    notional : float
        Amount returned at maturity by the zero-coupon bond.
    legs : list[Leg]
        The option ladder replicating the click payoffs.
    """

    notional: float
    legs: list[Leg]

    @classmethod
    def from_click_levels(cls, notional: float, up_levels: list[float]) -> "ClickFund":
        """Build the standard up-click ladder from ascending click levels.

        For levels [L1, ..., Ln]: long UIP(K=B=L_k) for every k, short
        UIP(K=L_k, B=L_{k+1}) for k < n.
        """
        if sorted(up_levels) != list(up_levels):
            raise ValueError("up_levels must be ascending.")
        legs = [Leg("up_in_put", +1.0, L, L) for L in up_levels]
        legs += [
            Leg("up_in_put", -1.0, up_levels[k], up_levels[k + 1])
            for k in range(len(up_levels) - 1)
        ]
        return cls(notional, legs)

    def option_value(self, S: float, r: float, q: float, sigma: float, T: float) -> float:
        """Present value of the option ladder only."""
        return sum(leg.price(S, r, q, sigma, T) for leg in self.legs)

    def value(self, S: float, r: float, q: float, sigma: float, T: float) -> float:
        """Total product value: discounted bond + option ladder."""
        return self.notional * np.exp(-r * T) + self.option_value(S, r, q, sigma, T)

    def delta(self, S: float, r: float, q: float, sigma: float, T: float) -> float:
        """Portfolio delta (finite differences)."""
        return fd_delta(lambda s, *a: self.option_value(s, *a), S, r, q, sigma, T)

    def gamma(self, S: float, r: float, q: float, sigma: float, T: float) -> float:
        """Portfolio gamma (finite differences)."""
        return fd_gamma(lambda s, *a: self.option_value(s, *a), S, r, q, sigma, T)

    def payoff(self, path: np.ndarray) -> float:
        """Product payoff at maturity for one simulated path (incl. bond)."""
        return self.notional + sum(leg.payoff(path) for leg in self.legs)
