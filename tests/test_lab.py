import numpy as np
import pytest

from flatminima.report.lab import run_scenario, worst_run


def test_worst_run_matches_loop():
    hits = np.random.default_rng(0).random(300) < 0.05
    slow = max(int(hits[i : i + 100].sum()) for i in range(201))
    assert worst_run(hits, 100) == slow
    assert worst_run(np.array([True, False, True]), 100) == 2


@pytest.fixture(scope="module")
def scenario():
    return run_scenario(0.95, seed=1, days=60, window=500)


def test_scenario_is_reproducible(scenario):
    again = run_scenario(0.95, seed=1, days=60, window=500)
    np.testing.assert_array_equal(scenario["ret"], again["ret"])
    np.testing.assert_array_equal(scenario["fhs"]["var"], again["fhs"]["var"])


def test_exceptions_match_the_exported_series(scenario):
    for m in ("fhs", "hs"):
        assert scenario[m]["exceptions"] == int((scenario["ret"] < -scenario[m]["var"]).sum())
        assert (scenario[m]["var"] > 0).all()


def test_filtered_var_moves_more_than_unfiltered(scenario):
    assert np.std(scenario["fhs"]["var"]) > np.std(scenario["hs"]["var"])


def test_coverage_is_the_confidence_level(scenario):
    """Regression: passing 0.01 instead of 0.99 made every scenario reject."""
    from flatminima.backtest.tests import christoffersen_cc

    hits = scenario["ret"] < -scenario["fhs"]["var"]
    assert scenario["fhs"]["cc_rejects"] == christoffersen_cc(hits, 0.99).rejects()
    one_in_hundred = np.zeros(400, dtype=bool)
    one_in_hundred[[50, 150, 250, 350]] = True
    assert not christoffersen_cc(one_in_hundred, 0.99).rejects()
