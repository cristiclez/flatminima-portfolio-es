# Validation summary

One page on whether the 99% VaR and the 97.5% Expected Shortfall of this engine can be trusted, and where not.
Figures come from [backtest_results.md](backtest_results.md) (1,000-day window) and
[backtest_w500.md](backtest_w500.md) (500-day window). This is a self-assessment by the author of the model, not
an independent validation.

**Conclusion.** Fit for one-day risk of liquid equity-like series with a 1,000-day window. With 500 days it
understates tail risk. It has not been tested for longer horizons or for single shares.

## What is being tested

GJR-GARCH(1,1) with Student-t innovations and filtered historical simulation (FHS), refitted every 20 days, on
SPY and on an equal-weight portfolio of 28 ETFs (EW). Each forecast uses only earlier data.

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

1. **The window matters more than the headline suggests.** The 1.01% figure starts on 2008-12-23, after the worst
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

More than 9 exceptions in 250 days (red zone), or a rejection of conditional coverage on new data. Neither
happened with the 1,000-day window; the most in any 250 days was 6 for EW and 5 for SPY.
