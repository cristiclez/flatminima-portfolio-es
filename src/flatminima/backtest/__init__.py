"""Regulatory-style backtesting of VaR and Expected Shortfall.

Kupiec, Christoffersen and the traffic light only need a boolean array of exceptions, so they
also work for positions valued outside this package.
"""

from flatminima.backtest.tests import (
    acerbi_szekely,
    basel_zone,
    christoffersen_cc,
    christoffersen_independence,
    kupiec_pof,
    traffic_light_windows,
)

__all__ = [
    "acerbi_szekely",
    "basel_zone",
    "christoffersen_cc",
    "christoffersen_independence",
    "kupiec_pof",
    "traffic_light_windows",
]
