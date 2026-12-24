"""Next-day scenarios from the fitted model: the entry point for other projects.

The rolling engine reports VaR/ES of a position whose P&L is the return itself. Anything with a
non-linear payoff (an option, a structured note) needs the whole predictive distribution, both
tails included, so that the position can be revalued in every scenario:

    for day in iter_scenarios(returns):
        pnl = reprice(day.simple_returns) - value_today
        var, es = historical_var_es(pnl, 0.99)

Each scenario is mu + sigma_{T+1} * z_i, with z_i the standardised residuals of the estimation
window (filtered historical simulation). They are real-world scenarios for risk measurement, NOT
risk-neutral paths: do not price with them.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from flatminima.risk.garch import GarchParams, conditional_variance, fit_garch


@dataclass(frozen=True)
class NextDay:
    """Predictive distribution for one day, built only from the returns before it."""

    label: Hashable  # index label of the forecast day; None for a day not yet observed
    params: GarchParams
    sigma: float  # one-step-ahead volatility forecast
    z: np.ndarray  # standardised residuals, in time order
    history: np.ndarray  # estimation window of log returns
    realised: float  # log return that then happened; NaN if not yet observed
    refitted: bool = True
    converged: bool = True  # False: the refit failed and the previous parameters were kept

    @property
    def log_returns(self) -> np.ndarray:
        """Equally likely scenarios for the next log return."""
        return self.params.mu + self.sigma * self.z

    @property
    def simple_returns(self) -> np.ndarray:
        """The same scenarios as simple returns, to move a price: S * (1 + r)."""
        return np.expm1(self.log_returns)


def _build(params: GarchParams, w: np.ndarray, label, realised, refitted, converged) -> NextDay:
    s2, s2_next = conditional_variance(params, w)
    z = (w - params.mu) / np.sqrt(s2)
    return NextDay(label, params, float(np.sqrt(s2_next)), z, w, realised, refitted, converged)


def next_day(returns: pd.Series | np.ndarray, window: int = 1000, model: str = "gjr") -> NextDay:
    """Scenarios for the day after the last observed return, fitted on the last ``window``."""
    r = np.asarray(returns, dtype=float)
    if len(r) < window:
        raise ValueError("series shorter than the estimation window")
    w = r[len(r) - window :]
    fit = fit_garch(w, model=model, compute_se=False)
    return _build(fit.params, w, None, float("nan"), True, fit.converged)


def iter_scenarios(
    returns: pd.Series, window: int = 1000, refit_every: int = 20, model: str = "gjr"
) -> Iterator[NextDay]:
    """One :class:`NextDay` per out-of-sample day, with no information from that day or later.

    Parameters are re-estimated every ``refit_every`` days (warm start); in between they are
    frozen, but the variance filter and the residuals use the latest window.
    """
    r = returns.to_numpy(dtype=float)
    if len(r) <= window:
        raise ValueError("series shorter than the estimation window")
    params: GarchParams | None = None
    for t in range(window, len(r)):
        w = r[t - window : t]
        refit = params is None or (t - window) % refit_every == 0
        converged = True
        if refit:
            fit = fit_garch(w, model=model, start=params, compute_se=False)
            if fit.converged or params is None:
                params = fit.params
            else:
                converged = False
        yield _build(params, w, returns.index[t], float(r[t]), refit, converged)
