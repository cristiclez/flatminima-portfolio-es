"""VaR of a position with a non-linear payoff, using flatminima from the outside.

    python examples/nonlinear_position.py

SYNTHETIC data. Every day we hold a fresh short straddle (one call and one put sold, both at the
money): it loses when the market moves a lot in either direction, so the lower tail of returns is
not enough and the position is revalued in every scenario. The straddle is valued with
Black-Scholes at a constant volatility, so volatility risk is ignored on purpose.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from flatminima.backtest import christoffersen_cc, kupiec_pof
from flatminima.data.synthetic import simulate_garch_t
from flatminima.risk import historical_var_es, iter_scenarios

VOL, MATURITY, DAY = 0.16, 0.25, 1 / 252


def straddle(spot, maturity: float, strike: float = 1.0, vol: float = VOL):
    """Black-Scholes value of a call plus a put (zero rates)."""
    spot = np.asarray(spot, dtype=float)
    s = vol * np.sqrt(maturity)
    d1 = np.log(spot / strike) / s + s / 2
    return spot * (2 * norm.cdf(d1) - 1) - strike * (2 * norm.cdf(d1 - s) - 1)


def pnl(simple_return):
    """One-day P&L of the short straddle, per unit of notional."""
    today = straddle(1.0, MATURITY)
    return today - straddle(1.0 + np.asarray(simple_return), MATURITY - DAY)


def run(returns: pd.Series, window: int = 1000, level: float = 0.99) -> pd.DataFrame:
    rows = []
    for day in iter_scenarios(returns, window=window):
        var, es = historical_var_es(pnl(day.simple_returns), level)
        rows.append((day.label, float(pnl(np.expm1(day.realised))), var, es))
    return pd.DataFrame(rows, columns=["day", "pnl", "var", "es"]).set_index("day")


def main() -> None:
    r, _ = simulate_garch_t(
        3000, omega=2e-6, alpha=0.04, beta=0.90, nu=6.0, gamma=0.08, rng=np.random.default_rng(7)
    )
    out = run(pd.Series(r))
    hits = (out["pnl"] < -out["var"]).to_numpy()
    print(f"SYNTHETIC: {hits.sum()} exceptions in {len(hits)} days ({hits.mean():.2%}, nominal 1%)")
    for test in (kupiec_pof(hits, 0.99), christoffersen_cc(hits, 0.99)):
        print(f"{test.name}: p = {test.p_value:.3f}")


if __name__ == "__main__":
    main()
