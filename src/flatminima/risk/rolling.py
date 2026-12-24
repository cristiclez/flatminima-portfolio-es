"""Rolling out-of-sample VaR/ES engine.

For each forecast date t (strictly after the first ``window`` observations):
  1. the model is (re)fitted on returns [t-window, t-1] every ``refit_every`` days (warm start);
  2. between refits the parameters are frozen but the variance filter and the standardised
     residuals are recomputed on the latest window, so forecasts use information up to t-1;
  3. FHS VaR/ES for day t are produced and stored next to the realised return.

No information from day t or later enters the forecast for day t. Steps 1 and 2 live in
:func:`flatminima.risk.scenarios.iter_scenarios`, which other projects can use directly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from flatminima.risk.fhs import fhs_var_es, historical_var_es
from flatminima.risk.scenarios import iter_scenarios


def rolling_risk(
    returns: pd.Series,
    window: int = 1000,
    refit_every: int = 20,
    model: str = "gjr",
    var_level: float = 0.99,
    es_level: float = 0.975,
) -> pd.DataFrame:
    """Rolling one-step-ahead VaR (``var_level`` and ``es_level``) and ES (``es_level``).

    Output columns: ret, mu, sigma, var_99, var_975, es_975 (names reflect the default
    levels), the unfiltered baselines hs_var_99 and hs_es_975, and ``zq_00 ...``: the lowest
    standardised residuals of the estimation window, which define the lower tail of the
    predictive distribution (needed by the Acerbi-Szekely Monte Carlo). Losses are positive
    numbers. ``DataFrame.attrs`` records the number of refits and failed refits.
    """
    m_tail = int(np.ceil((1.0 - es_level) * (window - 1))) + 1
    n_refits = n_failed = 0
    rows = []
    for day in iter_scenarios(returns, window=window, refit_every=refit_every, model=model):
        n_refits += day.refitted
        n_failed += not day.converged
        mu, sig = day.params.mu, day.sigma
        v_hi, _ = fhs_var_es(day.z, mu, sig, var_level)
        v_es, es = fhs_var_es(day.z, mu, sig, es_level)
        hv, _ = historical_var_es(day.history, var_level)
        _, hes = historical_var_es(day.history, es_level)
        tail = np.sort(day.z)[:m_tail]
        rows.append((day.realised, mu, sig, v_hi, v_es, es, hv, hes, *tail))

    out = pd.DataFrame(
        rows,
        index=returns.index[window:],
        columns=[
            "ret",
            "mu",
            "sigma",
            "var_99",
            "var_975",
            "es_975",
            "hs_var_99",
            "hs_es_975",
            *[f"zq_{k:02d}" for k in range(m_tail)],
        ],
    )
    out.attrs.update(n_refits=n_refits, n_failed_refits=n_failed, model=model, window=window)
    return out
