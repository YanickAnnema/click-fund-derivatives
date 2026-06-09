# Click Fund: Pricing & Hedging a Barrier-Ladder Structured Product

Closed-form and Monte Carlo pricing of a capital-protected "click fund":
a retail structured product that locks in gains when the underlying
(S&P 500 or Nvidia in the worked examples) touches predefined click levels.
Implemented as a tested package with closed-form and simulation cross-checks.

## Problem

A click fund promises retail investors capital protection plus locked-in
upside. The issuer must (1) price the embedded option ladder, (2) check
how faithfully a barrier-option replication tracks the marketed payoff,
and (3) hedge a product whose delta jumps at every click level.

## Methodology

- **Vanillas** (`black_scholes.py`): BSM with continuous dividend yield;
  analytic delta/gamma.
- **Barriers** (`barrier.py`): closed-form up-and-in puts (B ≥ K) and
  down-and-in calls (B ≤ K) under continuous monitoring (Hull). Validity
  regimes are enforced; knocked-in options collapse to vanillas. Greeks are computed by
  central finite differences and validated against analytic BS greeks,
  replacing the long hand-derived expressions of the original notebooks.
- **Product** (`product.py`): the ladder, long UIP(K=B=L_k), short
  UIP(K=L_k, B=L_{k+1}), pays (L* - S_T)+ with L* the highest level
  touched, plus a zero-coupon bond for capital protection.
- **Simulation** (`simulation.py`): exact log-normal GBM paths
  (vectorised), MC pricing with standard errors, and an issuer-side daily
  delta-hedge backtest with transaction costs.

## Key results (`examples/demo.py`, S0 = 1000, σ = 17.2%, r = 5.21%, 1y)

Fair value 965.96 (ZCB 949.23 + ladder 16.72) -> 3.4% issuer margin at a
1000 issue price. Monte Carlo cross-check: 963.76 ± 0.31 (the small gap is
the daily- vs continuous-monitoring bias, as expected). Delta-hedge
backtest (200 paths, daily, 5 bps): mean error -0.50 but std 45.5 and a
worst path of -200, the near-digital gamma at click levels makes this
product expensive to hedge, which is precisely why issuers charge the
margin.

## Usage

```bash
pip install -r requirements.txt
PYTHONPATH=src python examples/demo.py   # price + decomposition + hedge test
PYTHONPATH=src python -m pytest tests/   # parity, vanilla limits, MC checks
```

## Limitations & future work

- Flat volatility; no smile. Barrier products are very vega- and
  skew-sensitive, so a local/stochastic-vol extension matters in practice.
- Continuous-monitoring formulas vs. (typically) daily official fixings;
  a Broadie-Glasserman-Kou correction would reconcile the two.
- The replication pays (L* - S_T)+ rather than the discrete locked-gain
  schedule in the retail brochure; the original notebooks measured this
  gap by simulation, porting that analysis is future work.

## Economics & policy relevance

Structured retail products like click funds bundle a bond, a complex
option ladder and an issuer margin into a single price that retail buyers
cannot decompose, the demo's 3.4% embedded margin is invisible without
exactly the model in this repo. Post-2008 regulation responded on two
fronts: disclosure (the EU PRIIPs KID requires scenario-based performance
and cost disclosure) and product governance (MiFID II target-market
rules). The hedging backtest also illustrates the issuer-side prudential
point: barrier ladders concentrate gamma at discrete levels, so dealer
books hedging many similar retail products can generate correlated,
one-sided flows around popular index levels, a mechanism supervisors
(e.g. via EMIR reporting) monitor for market-stability reasons.

## Provenance

The product and the closed-form barrier pricing come from an MSc
derivatives project on structured products. New for this repo: the
finite-difference greeks (replacing hand-derived expressions), the product
abstraction, the Monte Carlo validation suite and the delta-hedge
backtest.

## References

- Hull, J. *Options, Futures and Other Derivatives*, barrier options.
- Broadie, M., Glasserman, P., & Kou, S. (1997). *A continuity correction
  for discrete barrier options.* Mathematical Finance 7(4).
