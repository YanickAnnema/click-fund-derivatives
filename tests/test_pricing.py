"""Pricing validation: parity relations, vanilla limits, MC agreement.

Run from the repo root with:  PYTHONPATH=src python -m pytest tests/
"""

import numpy as np
import pytest

from click_fund import (
    ClickFund,
    call_delta,
    call_price,
    down_and_in_call,
    fd_delta,
    fd_gamma,
    gamma,
    mc_price,
    put_price,
    up_and_in_put,
)

PARAMS = dict(S=1000.0, r=0.05, q=0.0003, sigma=0.17, T=1.0)


def test_put_call_parity():
    p = PARAMS
    lhs = call_price(p["S"], 1000, p["r"], p["q"], p["sigma"], p["T"]) - put_price(
        p["S"], 1000, p["r"], p["q"], p["sigma"], p["T"]
    )
    rhs = p["S"] * np.exp(-p["q"] * p["T"]) - 1000 * np.exp(-p["r"] * p["T"])
    assert lhs == pytest.approx(rhs, abs=1e-10)


def test_fd_greeks_match_analytic_bs():
    p = PARAMS
    args = (1000, p["r"], p["q"], p["sigma"], p["T"])
    assert fd_delta(call_price, p["S"], *args) == pytest.approx(
        call_delta(p["S"], *args), abs=1e-6
    )
    assert fd_gamma(call_price, p["S"], *args) == pytest.approx(
        gamma(p["S"], *args), rel=1e-4
    )


def test_knocked_in_barrier_is_vanilla():
    p = PARAMS
    # Spot at/above the barrier: up-and-in put == vanilla put.
    assert up_and_in_put(1300, 1200, 1200, p["r"], p["q"], p["sigma"], p["T"]) == pytest.approx(
        put_price(1300, 1200, p["r"], p["q"], p["sigma"], p["T"])
    )
    assert down_and_in_call(600, 700, 700, p["r"], p["q"], p["sigma"], p["T"]) == pytest.approx(
        call_price(600, 700, p["r"], p["q"], p["sigma"], p["T"])
    )


def test_barrier_price_bounded_by_vanilla():
    p = PARAMS
    uip = up_and_in_put(p["S"], 1200, 1200, p["r"], p["q"], p["sigma"], p["T"])
    vanilla = put_price(p["S"], 1200, p["r"], p["q"], p["sigma"], p["T"])
    assert 0.0 < uip < vanilla


def test_invalid_barrier_regime_raises():
    p = PARAMS
    with pytest.raises(ValueError):
        up_and_in_put(p["S"], 1400, 1200, p["r"], p["q"], p["sigma"], p["T"])
    with pytest.raises(ValueError):
        down_and_in_call(p["S"], 700, 900, p["r"], p["q"], p["sigma"], p["T"])


def test_mc_agrees_with_closed_form():
    p = PARAMS
    fund = ClickFund.from_click_levels(notional=1000.0, up_levels=[1200.0, 1400.0, 1600.0])
    analytic = fund.value(p["S"], p["r"], p["q"], p["sigma"], p["T"])
    mc, se = mc_price(fund, p["S"], p["r"], p["q"], p["sigma"], p["T"], n_paths=20_000, seed=1)
    # Daily monitoring underprices continuous knock-ins -> allow a small
    # systematic gap on top of 4 standard errors.
    assert abs(mc - analytic) < 4 * se + 0.02 * analytic


def test_click_fund_payoff_locks_gains():
    fund = ClickFund.from_click_levels(notional=1000.0, up_levels=[1200.0, 1400.0])
    # Path touches 1400 then collapses: both clicks locked -> payoff 1400.
    path = np.array([1000.0, 1410.0, 600.0])
    assert fund.payoff(path) == pytest.approx(1000.0 + (1200.0 - 600.0) - (1200.0 - 600.0) + (1400.0 - 600.0))
