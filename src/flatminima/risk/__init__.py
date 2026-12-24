"""Risk engine: GARCH/GJR estimation, filtered historical simulation, rolling VaR/ES.

The names below are the stable interface for other projects (see ``examples/``).
"""

from flatminima.risk.fhs import fhs_var_es, historical_var_es
from flatminima.risk.garch import GarchFit, GarchParams, fit_garch
from flatminima.risk.rolling import rolling_risk
from flatminima.risk.scenarios import NextDay, iter_scenarios, next_day

__all__ = [
    "GarchFit",
    "GarchParams",
    "NextDay",
    "fhs_var_es",
    "fit_garch",
    "historical_var_es",
    "iter_scenarios",
    "next_day",
    "rolling_risk",
]
