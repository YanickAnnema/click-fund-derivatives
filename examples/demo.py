"""Price, decompose and hedge an S&P-style click fund.

Product: EUR 1000 notional, capital protection
via a zero-coupon bond, up-click levels at 1200/1400/1600 replicated with
up-and-in put ladders. Run from the repo root:

    PYTHONPATH=src python examples/demo.py
"""

import numpy as np

from click_fund import ClickFund, delta_hedge_backtest, mc_price, simulate_gbm_paths

S0, R_RATE, Q_DIV, SIGMA, T = 1000.0, 0.0521, 0.00033, 0.172, 1.0


def main() -> None:
    fund = ClickFund.from_click_levels(notional=1000.0, up_levels=[1200.0, 1400.0, 1600.0])

    value = fund.value(S0, R_RATE, Q_DIV, SIGMA, T)
    option_value = fund.option_value(S0, R_RATE, Q_DIV, SIGMA, T)
    zcb = 1000.0 * np.exp(-R_RATE * T)
    print(f"Zero-coupon bond:      {zcb:8.2f}")
    print(f"Option ladder:         {option_value:8.2f}")
    print(f"Fair value:            {value:8.2f}  (issuer margin if sold at 1000: {1000 - value:+.2f})")
    print(f"Delta: {fund.delta(S0, R_RATE, Q_DIV, SIGMA, T):+.4f} | "
          f"Gamma: {fund.gamma(S0, R_RATE, Q_DIV, SIGMA, T):+.6f}")

    mc, se = mc_price(fund, S0, R_RATE, Q_DIV, SIGMA, T, n_paths=20_000, seed=7)
    print(f"\nMonte Carlo check:     {mc:8.2f} (s.e. {se:.2f}, daily monitoring)")

    # Issuer-side delta hedge on 200 paths.
    paths = simulate_gbm_paths(S0, R_RATE, Q_DIV, SIGMA, T, n_paths=200, seed=11)
    errors = delta_hedge_backtest(fund, paths, R_RATE, Q_DIV, SIGMA, T, cost_bps=5.0)
    print("\nDelta-hedge backtest (200 paths, daily rebalancing, 5 bps costs):")
    print(f"  mean hedging error:  {errors.mean():+8.2f}")
    print(f"  std  hedging error:  {errors.std(ddof=1):8.2f}")
    print(f"  worst path:          {errors.min():+8.2f}")
    print("  (dispersion = residual gamma risk near the click levels)")


if __name__ == "__main__":
    main()
