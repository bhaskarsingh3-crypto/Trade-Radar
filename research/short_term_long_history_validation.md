# Short-Term Strategy Long-History Validation (Research Only)

## Scope
- Validate the current live Short-Term rule from `short_term_engine.py` without changing production code.
- Test a minimum 2005-01-03 through latest available EOD date, subject to audited data coverage.
- Primary universe: historical Nifty 200 constituents by effective date (point-in-time); secondary robustness universe: historical Nifty 500 where data coverage is reliable.
- Include delisted/inactive securities where identity and OHLC history can be mapped. Never silently substitute today's constituents for past membership.

## Data sources to audit before use
1. NSE EOD adjusted OHLCV archive: https://github.com/ancap97/NSEDATA4ME (NSE bhavcopy-derived, includes delisted/inactive securities; verify health checks, missing dates and corporate-action adjustment warnings).
2. Historical index membership reconstruction: https://github.com/BKKB20/nse-index-history (28 NSE indices, 2004-2026; inspect its documented scanned-circular and pre-2010 mapping gaps).
3. Cross-check Nifty 500 monthly PIT data: https://github.com/prathmeshgupta/nifty-pit-universe (Jan 2005-Sep 2026; independent cross-check, not sole authority).

## Strategies to compare
A. Live Short-Term baseline exactly as implemented: close > EMA50 > EMA200; EMA50 rising over 10 sessions; low touches/breaches EMA20; close reclaims EMA20; close > prior close. Signal only on completed daily candle; entry at next session open.
B. Baseline + ADX thresholds (18, 20, 25), computed without lookahead.
C. Baseline + volume expansion thresholds (1.2x, 1.5x, 2.0x prior 20-session average).
D. Baseline + candlestick confirmation (bullish engulfing, hammer) only when objectively defined.
E. Trend breakout / tight-range breakout + volume, as a separate candidate.
F. Combined filters only after individual filters have been evaluated.

## Execution and portfolio assumptions
- Long-only cash equities; no leverage; max 3 concurrent positions (also report unconstrained per-trade event study separately).
- Next-session open entry; realistic gap handling; stop/target intraday ambiguity resolved conservatively (stop first).
- Test 5, 10, 20 and 40 session exits, ATR-based stops and fixed 3%/4% targets as separate models.
- Report 0.30%, 0.50% and 0.75% round-trip friction sensitivity, and document whether brokerage, STT, exchange charges, GST, stamp duty and slippage are included.
- Rank simultaneous signals deterministically; position sizing and capital allocation must be identical across candidates.
- Mark open positions to market at test end; do not omit them from portfolio equity.

## Market-regime and validation splits
- Report annual performance and regimes: 2005-07, 2008-09, 2010-13, 2014-17, 2018-19, 2020-21, 2022, 2023-24, 2025-latest.
- Use chronological development/validation/out-of-sample splits; do not tune thresholds on the final holdout.
- Report trade count, win rate, average/median net return, profit factor, expectancy, max portfolio drawdown, CAGR, exposure, turnover, holding period, and worst year.
- Report results by large/mid/small cap and liquidity buckets where historical classifications are available.

## Acceptance gate
No production changes unless a candidate beats the exact live baseline out-of-sample after costs, has a sufficient trade sample, improves risk-adjusted portfolio results, and remains robust across market regimes and universes. Preserve all live scanners until then.

## Known limitations
- Third-party reconstructed PIT universes have documented coverage gaps; reconcile with NSE circulars and data-quality checks.
- Corporate-action adjusted OHLCV must be validated before computing EMA/ATR/candles.
- This is research, not a claim of future returns.

## Actual execution outcome — 2 January 2027

The intended 2005–2026 price-history scope could not be fully achieved. The monthly point-in-time Nifty 500 membership source spans 2005–2026, but the audited adjusted NSE price store for the matched PIT ISINs begins on 22 June 2011. Signal eligibility was conservatively capped at the latest PIT membership availability date, 10 October 2026; later price bars were retained only to manage open positions. The 2008 crisis and 2005–2010 are therefore not tested.

The final study used 1,780,929 PIT-eligible daily rows across 1,064 ISINs. The source healthcheck passed with zero adjustment warnings and zero integrity-review breaks.

The best candidate was the current EMA20 pullback baseline plus ADX(14) > 25 and at least 60% of eligible PIT Nifty 500 constituents above their own EMA200. A 20-session time exit outperformed fixed 3%/4% targets with ATR stops. A 20% NAV allocation per position (maximum three positions) reduced the full-sample drawdown to 36.64%, with 8.28% CAGR; the 2022–10 October 2026 holdout showed 9.44% CAGR and 21.42% maximum drawdown. Portfolio cost sensitivity remained positive through a 0.75% round-trip cost at the one-third-slot test sizing.

**Decision:** research candidate only; paper-trading/forward observation recommended. No production changes authorized or made. See [short_term_backtest_findings.md](short_term_backtest_findings.md) for the full results and limitations.
