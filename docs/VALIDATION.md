# Validation summary

One page on whether the 99% VaR and the 97.5% Expected Shortfall of this engine can be trusted, and where not.
Figures come from [backtest_results.md](backtest_results.md) (1,000-day window) and
[backtest_w500.md](backtest_w500.md) (500-day window). This is a self-assessment by the author of the model, not
an independent validation.

**Conclusion.** From 2008-12-23 to 2026-10-12, with a 1,000-day window, no test rejects the one-day VaR and ES of
SPY and of an equal-weight ETF portfolio. The 500-day run, which also covers 2008, is rejected in 4 of 14 tests.
Window and period change together, so the cause is not identified. The engine has not been tested on other market series,
on longer horizons or on single shares.

## What is being tested

GJR-GARCH(1,1) with Student-t innovations and filtered historical simulation (FHS), refitted every 20 days, on
SPY and on an equal-weight portfolio of 28 ETFs, 7 of them bonds or gold (EW). Each forecast uses only earlier data.

## Evidence

| Check | 1,000-day window (from 2008-12-23) | 500-day window (from 2006-12-28) |
|---|---|---|
| VaR 99% exceptions, SPY (1% expected) | 45 of 4,477 (1.01%) | 70 of 4,977 (1.41%) |
| VaR 99% exceptions, EW (1% expected) | 45 of 4,477 (1.01%) | 63 of 4,977 (1.27%) |
| FHS tests rejected at 5% | 0 of 14 | 4 of 14 |
| Unfiltered historical VaR, tests rejected | 4 of 6 | 6 of 6 |

The four rejections with 500 days: coverage of the 99% VaR for SPY (Kupiec and conditional coverage) and the
size of the losses beyond the 97.5% VaR for SPY and EW (Acerbi-Szekely Z1).

## Findings

1. **The result is less solid than the headline suggests.** The 1.01% figure starts on 2008-12-23, after the worst
   of the crisis. The 500-day run includes it and is worse. The two runs differ in window *and* period, so the
   gap cannot be attributed to either one alone.
2. **Filtering is what works.** Unfiltered historical simulation has a similar count with 1,000 days, but its
   exceptions cluster (Christoffersen rejects).
3. **Not rejecting is not proving.** With 1% events, the tests miss moderate errors. The tests overlap and are
   not corrected for multiple testing.

## Limits

- One-day horizon; log returns stand in for P&L.
- ETFs that still exist today (survivorship bias) and Yahoo Finance prices.
- One model family. The simulations used to check the code share its assumptions, so they test the
  implementation, not whether markets behave this way.
- Not a regulatory model: "FRTB-style" only means ES at 97.5% with backtesting.

## What would change the conclusion

On new data, a rejection of coverage, conditional coverage or Acerbi-Szekely at 5%. None happened with the
1,000-day window, but Z1 for SPY was close (p = 0.067).

The traffic light is an earlier warning, not the criterion. Five or more exceptions in 250 days (yellow zone) call
for a review of what happened. The 1,000-day run reached that zone (at most 6 for EW and 5 for SPY). The 500-day
run never left it for red (at most 6 and 8), although four tests reject it: a clean light is not enough.
