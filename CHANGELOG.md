# Changelog

## 1.0.0 (2026-12-24)

Closing version. The published results are those of v0.1.0: they were **not** recomputed.

- **Added** `flatminima.risk.iter_scenarios` and `next_day`: the full next-day distribution, so that other
  projects can revalue their own positions. The rolling engine now uses the same code.
- **Added** `examples/nonlinear_position.py`, a short straddle on synthetic data.
- **Added** a one-page [validation summary](docs/VALIDATION.md), an MIT license and this file.
- **Changed** `cvxpy` is now optional (`pip install "flatminima[portfolio]"`): the risk engine does not need it.
- **Fixed** `make evidence` silently left out the number of tests.

## 0.1.0 (2026-10-25)

GARCH/GJR estimation, filtered historical simulation, VaR/ES backtests, convex baselines, and Adam vs SAM
with a negative result.
