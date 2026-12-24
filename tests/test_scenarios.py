import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flatminima.data.synthetic import simulate_garch_t
from flatminima.risk import (
    fit_garch,
    historical_var_es,
    iter_scenarios,
    next_day,
    rolling_risk,
    scenarios,
)

TRUE = dict(omega=2e-6, alpha=0.03, gamma=0.08, beta=0.90, nu=6.0)


@pytest.fixture(scope="module")
def series():
    r, _ = simulate_garch_t(900, rng=np.random.default_rng(5), **TRUE)
    return pd.Series(r, index=pd.bdate_range("2015-01-05", periods=900))


@pytest.fixture(scope="module")
def days(series):
    return list(iter_scenarios(series, window=600, refit_every=50))


def test_scenarios_reproduce_the_rolling_engine(series, days):
    """VaR/ES computed from the scenarios equal those of the engine, day by day."""
    fc = rolling_risk(series, window=600, refit_every=50)
    assert [d.label for d in days] == list(fc.index)
    v99 = [historical_var_es(d.log_returns, 0.99)[0] for d in days]
    v975, es = zip(*[historical_var_es(d.log_returns, 0.975) for d in days], strict=True)
    np.testing.assert_allclose(v99, fc["var_99"], rtol=1e-9)
    np.testing.assert_allclose(v975, fc["var_975"], rtol=1e-9)
    np.testing.assert_allclose(es, fc["es_975"], rtol=1e-9)
    np.testing.assert_array_equal([d.realised for d in days], fc["ret"])


def test_next_day_matches_a_fresh_fit_of_the_iterator(series, days):
    """Standing at the end of day 600 gives the first forecast of the iterator."""
    live = next_day(series.iloc[:600], window=600)
    assert live.label is None and np.isnan(live.realised)
    np.testing.assert_allclose(live.log_returns, days[0].log_returns, rtol=1e-12)


def test_simple_returns_move_prices(days):
    d = days[0]
    np.testing.assert_allclose(1 + d.simple_returns, np.exp(d.log_returns), rtol=1e-12)
    assert len(d.z) == 600 and (d.simple_returns > -1).all()


def test_iterator_does_not_look_ahead(series, days):
    changed = series.copy()
    changed.iloc[700:] = 0.05
    other = list(iter_scenarios(changed, window=600, refit_every=50))
    for a, b in zip(days[:101], other[:101], strict=True):  # the forecast for day 700 included
        np.testing.assert_array_equal(a.log_returns, b.log_returns)
    assert not np.allclose(days[102].log_returns, other[102].log_returns)


def test_short_series_rejected(series):
    with pytest.raises(ValueError):
        next_day(series.iloc[:300], window=600)
    with pytest.raises(ValueError):
        list(iter_scenarios(series.iloc[:600], window=600))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_missing_values_are_an_error_not_a_blank_forecast(series, bad):
    broken = series.copy()
    broken.iloc[700] = bad
    for call in (
        lambda: rolling_risk(broken, window=600),
        lambda: next_day(broken, window=600),
        lambda: fit_garch(broken.to_numpy()),
        lambda: historical_var_es(broken.to_numpy(), 0.99),
    ):
        with pytest.raises(ValueError, match="1 missing or infinite"):
            call()


def test_failed_fits_are_counted_from_the_first_one(series, monkeypatch):
    monkeypatch.setattr(
        scenarios,
        "fit_garch",
        lambda *a, **k: dataclasses.replace(fit_garch(*a, **k), converged=False),
    )
    out = rolling_risk(series, window=600, refit_every=100)
    assert out.attrs["n_refits"] == out.attrs["n_failed_refits"] == 3


def test_example_loses_on_both_sides_and_var_has_the_right_size(series):
    path = Path(__file__).parents[1] / "examples" / "nonlinear_position.py"
    spec = importlib.util.spec_from_file_location("nonlinear_position", path)
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    # put-call parity at zero rates: call - put = S - K, so straddle >= |S - K|
    s = np.array([0.8, 1.0, 1.2])
    assert (ex.straddle(s, 0.25) >= np.abs(s - 1)).all()
    assert ex.pnl(0.0) > 0 > max(ex.pnl(0.05), ex.pnl(-0.05))
    out = ex.run(series, window=600)
    assert len(out) == 300 and (out["es"] >= out["var"]).all()
    # 300 days, 3 exceptions expected: rules out a VaR far too low or far too high
    assert 1 <= (out["pnl"] < -out["var"]).sum() <= 9
    assert (out["pnl"] < -3 * out["var"]).sum() == 0
