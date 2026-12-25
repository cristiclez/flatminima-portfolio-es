# flatminima-portfolio-es

**[Try it on my website](https://cristinagonzalez.vercel.app/en/projects/flatminima)** · [En español](https://cristinagonzalez.vercel.app/proyectos/flatminima)

**Portfolio Risk Engine & Sharpness-Aware Allocator** (v1.0.1)

![45 days out of 4,477 in which the SPY loss exceeded the 99% VaR, one dot per day, grouped](docs/figures/cover.png)

> **En español.** Motor de riesgo de cartera: estima la volatilidad con GARCH, mide cuánto se puede perder (VaR y
> Expected Shortfall) y comprueba si esas medidas aciertan. También prueba SAM para construir carteras, con resultado
> negativo. El resto del documento está en inglés.

A risk engine (GARCH / filtered historical simulation, VaR and Expected Shortfall with
regulatory-style backtesting) and a differentiable portfolio allocator trained with
Sharpness-Aware Minimization (SAM), benchmarked against Adam and convex baselines.

> **Status: v1.0, closed.** No new features are planned here; the next project builds on its risk engine (see
> [Using the engine](#using-the-engine-in-another-project)). The SAM result is negative (see Adam vs SAM). Nothing here
> claims regulatory (FRTB) compliance; "FRTB-style" means ES at 97.5% with backtesting.

## At a glance

| Question | Answer from this repository |
|---|---|
| How often is the 99% VaR exceeded? | SPY, FHS-GJR, 1,000-day window: 45 of 4,477 out-of-sample days (1.01%, nominal 1%) |
| Does filtering volatility matter? | Unfiltered historical simulation gets a similar count but fails Christoffersen: its exceptions cluster |
| Where does the model fail? | With a 500-day window, which puts 2008 out of sample, 4 of 14 FHS-GJR tests reject |
| Does SAM beat Adam? | No benefit found: four Sharpe differences of -0.02, all intervals include zero |

**Contents:** [Quick start](#quick-start) · [Data](#data) · [Limitations](#known-limitations) · [Using the engine](#using-the-engine-in-another-project) · [Risk engine](#risk-engine) · [Backtesting](#backtesting) · [Portfolios](#portfolio-baselines) · [Adam vs SAM](#adam-vs-sam) · [Risk lab](#risk-lab)

**One page to start with:** [validation summary](docs/VALIDATION.md) · **What changed:** [CHANGELOG](CHANGELOG.md)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install            # editable install with dev + data extras
make data-synthetic     # offline demo on SYNTHETIC data (labelled as such)
make data               # real data from Yahoo Finance (needs internet)
make risk               # rolling VaR/ES forecasts (after `make data`)
make backtest           # formal backtests -> docs/backtest_results.md
make robustness         # 500-day window variant (out-of-sample covers 2008)
make portfolio          # walk-forward baselines -> docs/portfolio_baselines.md
make riskfree       # 3-month T-bill (FRED DTB3) into the database (after `make data`)
make figures        # PNGs from the stored tables -> docs/figures/ (needs matplotlib)
make evidence       # docs/CV_EVIDENCE.md: numbers recomputed from the database + commit hash
make experiments    # spec B: Adam vs SAM + Hessian analysis -> docs/portfolio_specB.md (needs torch)
make test               # pytest
make lint               # ruff
```

On Windows (PowerShell): `.venv\Scripts\activate`, and run the `python -m ...` commands from the Makefile directly if `make` is unavailable.

## Data

- **Real:** daily adjusted closes of 28 liquid US-listed ETFs from 2005 via Yahoo Finance
  (`yfinance`), and the 3-month T-bill rate from FRED. The data are **never committed**; `make data` and
  `make riskfree` rebuild them. Read the current terms of [Yahoo](https://legal.yahoo.com/ie/en/yahoo/terms/otos/index.html)
  and [FRED](https://fred.stlouisfed.org/legal/) first: they restrict automated collection and storage.
- **Synthetic:** GARCH(1,1)-t simulations with known parameters, used to validate
  estimators and tests and to run the pipeline offline. Any result computed on synthetic
  data is labelled as such.

## Known limitations

- Survivorship bias: the universe contains only ETFs that exist today.
- Yahoo adjusted prices can contain errors; the quality checks flag, but do not fix, them.
- One extreme observation is flagged and deliberately retained: EWZ, 2020-03-16
  (log return approx. -0.26), consistent with same-day falls in SPY and EEM (COVID-19 crash).

## Using the engine in another project

The risk engine and the backtests only need numpy, pandas, scipy and duckdb. The stable interface is
`flatminima.risk` and `flatminima.backtest`:

```python
from flatminima.backtest import christoffersen_cc, kupiec_pof
from flatminima.risk import historical_var_es, iter_scenarios

for day in iter_scenarios(log_returns, window=1000):   # nothing from that day or later is used
    pnl = my_position(day.simple_returns)              # revalue in every scenario
    var, es = historical_var_es(pnl, 0.99)             # losses are positive numbers
```

[`examples/nonlinear_position.py`](examples/nonlinear_position.py) does this for a short straddle on
**synthetic** data and backtests it. Two warnings:

- The scenarios are real-world ones, for measuring risk. They are not risk-neutral, so do not price with them.
- The scenarios move one risk factor. If the value of a position always rises with the market, its exceptions fall on
  (almost) the same days as those of the underlying, and the backtest adds little. If it also depends on something
  else, such as volatility, a VaR without that factor leaves out part of the risk.

Missing values raise an error: clean the series first.

## Risk engine

**Model.** GARCH(1,1) and GJR-GARCH(1,1) with unit-variance Student-t innovations, exact
maximum likelihood (SLSQP, covariance-stationarity constraint), standard errors from the
numerical observed Hessian, and Hessian condition number reported per fit.

**Forecasts.** Rolling window of 1,000 days, refit every 20 days (warm start), one-step-ahead
filtered historical simulation (Barone-Adesi et al., 1999): VaR at 99% and 97.5%, and ES at
97.5% (the FRTB-style level). Losses are positive numbers on a unit-notional position, with
log returns as the P&L proxy. Unfiltered historical simulation is kept as a baseline.

**What has been verified (all on simulated data with known truth).**

- Parameter recovery: the mean MLE over 10 replications matches the true GARCH and GJR
  parameters within stated tolerances (`tests/test_garch.py`).
- Cross-check against the `arch` package (`scripts/validate_against_arch.py`): alpha, beta and
  gamma agree to about 1e-4; nu to about 1e-2.
- Ljung-Box and ARCH-LM implementations match `statsmodels` to machine precision.
- No look-ahead: changing returns from day k onwards leaves every forecast up to day k unchanged.
- Properties (Hypothesis): ES >= VaR at the same level, VaR increasing in confidence,
  scale equivariance, vectorised variance filter equals the textbook loop.

## Backtesting

**Tests.** Kupiec proportion-of-failures (Kupiec, 1995), Christoffersen independence and
conditional coverage (Christoffersen, 1998), Basel traffic light over rolling 250-day windows,
and Acerbi-Szekely Z1/Z2 for ES at 97.5% (Acerbi and Szekely, 2014). Z1/Z2 p-values come from
a Monte Carlo under H0 that draws each day's P&L from that day's own FHS predictive
distribution. A test "passes" when it does not reject at 5%; passing is weaker than proving
the model correct, and no multiple-testing correction is applied.

**How the tests themselves were validated (simulated data with known truth).**

- Kupiec and Christoffersen agree with independent implementations (binomial log-pmf and an
  explicit Markov-chain likelihood). Basel zones reproduce the published 250-day table.
- Size and power: Kupiec and Christoffersen reject at about their nominal rate under H0 and
  reject clearly wrong models. For Acerbi-Szekely, a 1,500-replication study under H0 gave
  rejection rates of 4.4% (Z1) and 5.7% (Z2) at the 5% level.
- End to end, on one simulated series: a correctly specified FHS-GJR model is not rejected by any test,
  while the same forecasts scaled down by 35% are rejected by Kupiec, Christoffersen and Acerbi-Szekely Z2.
- Unfiltered historical simulation passes Kupiec on clustered data but fails Christoffersen
  independence, which is the practical reason to run both tests.

**Real-data results.** Run `make backtest` after `make risk`; the report is written to
`docs/backtest_results.md`. The default 1,000-day window means the out-of-sample period starts on
2008-12-23, so the 2008 peak lies inside the estimation window; `make robustness` repeats the exercise
with a 500-day window so that 2008 is evaluated out of sample (at the cost of noisier estimates).

## Portfolio baselines

**Estimators.** Sample covariance, Ledoit-Wolf (2004) shrinkage (matches `scikit-learn` to
machine precision) and Random-Matrix-Theory cleaning (eigenvalues inside the Marchenko-Pastur
bulk replaced by their mean). **Strategies** (long-only, fully invested): equal weight, minimum
variance with each estimator, and minimum CVaR at 97.5% (Rockafellar-Uryasev, cvxpy/Clarabel).

**Evaluation.** Walk-forward with a 252-day lookback and monthly (21-day) rebalancing; each
rebalance sees only past data (tested: altering later returns leaves earlier results unchanged).
Transaction costs are explicit (5 bps per unit of traded notional). Sharpe ratios carry Moving
Block Bootstrap intervals (block of order n^(1/3), all strategies resampled jointly, so
differences versus equal weight are paired).

**Honest note on the estimators.** In a controlled simulation (one common factor plus noise,
N=28-50 assets, T=60-252 days) neither Ledoit-Wolf nor RMT beat the sample covariance
consistently: they won in some configurations and lost in others. This repository therefore
makes no claim that they improve the portfolios; the real-data comparison is reported as
measured. The Moving Block Bootstrap behaves as expected: its interval is wider than an i.i.d.
bootstrap under autocorrelation, and coverage was 92.5% for a nominal 95% on i.i.d. data.

## Adam vs SAM

The allocator minimises in-sample CVaR and is trained with Adam and with SAM (Foret et al., 2021), using the same number of
gradient evaluations. The design, the tests and why this specification is post hoc: [docs/ALLOCATOR.md](docs/ALLOCATOR.md).

**Result on real data** (`docs/portfolio_specB.md`, 2008-07 to 2026-10, 4,595 out-of-sample days, three seeds for the policy networks): SAM showed **no out-of-sample benefit** over Adam. All four paired Sharpe differences are -0.02 with 95% intervals that include zero (widest: -0.07 to +0.03). SAM did not find clearly flatter minima either: for the direct allocator its largest Hessian eigenvalue was 1.3-1.4x that of Adam; for the policy network 0.90-0.93x, without an uncertainty interval. The capped optimised portfolios have much lower volatility and drawdown than equal weight (about 6% vs 15% volatility; -19% vs -38% maximum drawdown) but no Sharpe improvement over it is demonstrated. The learned allocators do not beat the convex minimum-variance baseline. One market, one path, specification chosen post hoc.

![Growth of excess return](docs/figures/fig3_cumulative_specB.png)
![Drawdown](docs/figures/specB_drawdown.png)
![SAM minus Adam, paired Sharpe](docs/figures/specB_paired_sharpe.png)
![Hessian largest eigenvalue](docs/figures/fig4_curvature_specB.png)

Reproduce: `make data`, `make riskfree`, `make experiments` (about 25 minutes), `make figures`. Every number that may be quoted on a CV is recomputed from the database, with its command, limits and git commit, in `docs/CV_EVIDENCE.md` (`make evidence`).

## Risk lab

`python -m flatminima.report.lab --out lab.json` runs the same rolling engine on 120 **simulated** markets (three volatility persistences, 40 seeds each, 400 evaluated days). Parameters are re-estimated, never given. Markets in which Christoffersen conditional coverage rejects the 99% VaR at 5%, out of 40:

| Persistence | FHS-GJR | Unfiltered historical |
|---|---|---|
| 0.90 | 3 | 5 |
| 0.95 | 0 | 9 |
| 0.98 | 2 | 17 |

The simulated data come from the same model family the engine fits, which favours the filtered method. With about four expected exceptions per market, p-values are approximate.

## Authorship

The idea and the base of the project (v0.1) are mine: Cristina González Fernández. An AI assistant guided me through
that version, but I wrote and tested all of its code myself. The risk lab and the closing work
for v1.0 and v1.0.1 (scenario interface and the engine code moved into it, tests, evidence report, example, validation summary
and documentation) were developed with AI assistance.

> **En español.** La idea y la base del proyecto (v0.1) son mías. En esa versión me fue guiando una IA, pero escribí y
> probé yo todo el código. El laboratorio de riesgo y el cierre de las versiones 1.0 y 1.0.1 (interfaz de escenarios y el código del motor que pasó a ella, pruebas, informe de evidencias, ejemplo, hoja de
> validación y documentación) se han hecho con ayuda de IA.

## License

[MIT](LICENSE) for the code. Market data are not included and keep their providers' terms.
