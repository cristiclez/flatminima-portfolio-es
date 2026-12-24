# Changelog

## 1.0.1 (2026-12-24)

Corrections after a review of 1.0.0. No new features; the published results do not change.

- **Fixed** missing or infinite values now raise an error. Before, a single one silently blanked every forecast that
  used it, and the blank days counted as days without exceptions.
- **Fixed** a first fit that does not converge is now counted as failed.
- **Changed** the validation summary no longer blames the 500-day window for its rejections, and its alarm criterion
  is stricter.
- **Tests** Z1 is now checked for losses that are too large, the look-ahead test covers the forecast day itself,
  and the example's VaR is checked for being too high as well as too low.
- **Docs** shorter README; the details of Adam vs SAM moved to [docs/ALLOCATOR.md](docs/ALLOCATOR.md).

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
