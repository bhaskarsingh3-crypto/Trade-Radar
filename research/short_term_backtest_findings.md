# Short-Term Scanner — Final Backtest Findings

**Date:** 2 January 2027  
**Status:** Research only. No production or live scanner changes were made.

## Conclusion

The strongest tested candidate is the existing EMA20 pullback signal with two additional filters:

1. Stock ADX(14) above 25.
2. At least 60% of eligible point-in-time Nifty 500 constituents above their own 200-day EMA.

Use next-session-open entry, rank simultaneous signals by 63-session momentum, hold for 20 trading sessions, and exit at the 20th session close. The portfolio test used a maximum of three concurrent positions.

The fixed 3%/4% profit targets combined with 1.5–2.5 ATR stops were unprofitable in the tested portfolio simulations. The time-based exit performed substantially better.

**Research sizing candidate:** 20% of portfolio NAV per position, maximum three positions (up to 60% deployed, 40% cash). This reduced the candidate's maximum drawdown while preserving positive returns. This is a paper-trading proposal only, not a production instruction.

## Data coverage and limitations

- Universe: monthly point-in-time Nifty 500 constituents, not today's constituents projected backwards.
- PIT membership source documents 261 monthly snapshots from January 2005 to September 2026.
- Latest membership availability in the downloaded PIT file: 10 October 2026.
- Adjusted NSE EOD source healthcheck: healthy; 4,665 securities; zero adjustment warnings, zero integrity-review breaks.
- Usable price history for the PIT ISIN universe: 22 June 2011 to 30 December 2026.
- Signal eligibility was capped at the latest PIT membership availability date (10 October 2026); later price bars were retained only to manage positions already opened.
- Final strict-PIT audit: 1,780,929 eligible daily rows across 1,064 ISINs; 6,941,722 full-history rows available for indicator warm-up and position management.

**Important gap:** the PIT membership file goes back to 2005, but the downloaded adjusted-price store did not provide matched price history for this PIT universe before 22 June 2011. A second raw NSE archive was also audited; its historical ISIN join returned zero matches for 2005–2010 and unreliable matches in later years. Those rows were not used. Therefore the 2008 global financial crisis and 2005–2010 are **not tested**. This is a roughly 15-year price-history study, not a complete 21-year backtest.

Price-return calculations do not include dividends or rights issues. Round-trip cost sensitivity is modelled as a flat haircut, not a broker contract-note reconstruction.

## Exact entry logic

The live Short-Term baseline was reproduced:

- Close above EMA50 above EMA200.
- EMA50 higher than its value 10 sessions earlier.
- Low touches or falls below EMA20.
- Close finishes back above EMA20.
- Close is above the previous close.
- Only completed daily candles are evaluated.

The candidate adds ADX(14) above 25 and market breadth of at least 60% (the share of eligible PIT Nifty 500 stocks with a valid EMA200 that close above their own EMA200).

Entry is at the next session's open. Simultaneous signals are ranked by 63-session momentum.

## Event-study results

Twenty-session forward returns, next-session-open entry, 0.5% assumed round-trip cost. These are overlapping per-stock events, not portfolio returns.

| Signal | Period | Trades | Win rate | Average net return | Profit factor |
|---|---|---:|---:|---:|---:|
| Current baseline | 2022–10 Oct 2026 | 22,146 | 48.22% | 0.452% | 1.127 |
| ADX25 + breadth60 | 2022–10 Oct 2026 | 4,362 | 50.41% | 1.407% | 1.431 |

The candidate remained positive across the chronological splits:

| Period | Trades | Win rate | Average net return | Profit factor |
|---|---:|---:|---:|---:|
| Development 2011–2017 | 6,887 | 52.27% | 2.095% | 1.687 |
| Validation 2018–2021 | 4,073 | 49.18% | 1.340% | 1.387 |
| Out of sample 2022–10 Oct 2026 | 4,362 | 50.41% | 1.407% | 1.431 |

## Three-position portfolio results

20-session time exit, next-open entries, 63-session momentum ranking, maximum three positions, equal one-third NAV slots, 0.5% round-trip cost.

| Strategy | Period | Trades | Win rate | Average net trade | PF | CAGR | Max drawdown |
|---|---|---:|---:|---:|---:|---:|---:|
| Current baseline | 2011–2026 | 540 | 48.89% | 1.253% | 1.352 | 11.44% | -56.29% |
| ADX25 only | 2011–2026 | 531 | 46.70% | -0.149% | 0.966 | -5.41% | -83.84% |
| ADX25 + breadth60 | 2011–2026 | 272 | 52.57% | 2.511% | 1.683 | 12.92% | -54.26% |
| Current baseline | 2022–2026 | 176 | 50.00% | 1.077% | 1.255 | 7.26% | -53.16% |
| ADX25 + breadth60 | 2022–2026 | 94 | 52.13% | 2.596% | 1.726 | 15.24% | -33.79% |

The ADX25 filter alone did not work. The market-breadth condition is important.

## Position sizing sensitivity

For ADX25 + breadth60, 20-session exit, 0.5% cost, maximum three positions:

| NAV per position | Maximum deployment | 2011–2026 CAGR | 2011–2026 max DD | 2022–2026 CAGR | 2022–2026 max DD |
|---|---:|---:|---:|---:|---:|
| 20% | 60% | 8.28% | -36.64% | 9.44% | -21.42% |
| 25% | 75% | 10.13% | -43.81% | 11.62% | -26.23% |
| 30% | 90% | 11.89% | -50.29% | 13.74% | -30.83% |
| 33.33% | 100% | 12.92% | -54.26% | 15.24% | -33.79% |

The 20% slot is the only tested sizing level that kept the full-sample drawdown within a 30–40% risk envelope.

## Transaction-cost sensitivity

For ADX25 + breadth60, one-third NAV slots, 20-session exit:

| Round-trip cost | Full-period CAGR | Full-period max DD | OOS CAGR | OOS max DD |
|---|---:|---:|---:|---:|
| 0.30% | 14.27% | -53.13% | 16.71% | -33.23% |
| 0.50% | 12.92% | -54.26% | 15.24% | -33.79% |
| 0.75% | 11.26% | -55.63% | 13.42% | -34.48% |

The candidate remained profitable under all three tested cost assumptions.

## Exit and pattern findings

- Fixed 3%/4% targets with ATR stops (1.5–2.5 ATR) were unprofitable in the tested portfolio models, despite high win rates. Losses outweighed the fixed winners.
- The 20-session time exit was materially stronger.
- Bullish-engulfing confirmation did not improve the recent holdout (average net return -0.080%, PF 0.978).
- Volume expansion helped somewhat, but was weaker than ADX25 plus market breadth60.
- Adding many candle patterns is not supported by these results.

## Decision

**Best research candidate:** baseline EMA20 pullback + ADX above 25 + Nifty 500 breadth above 60%, next-session-open entry, 63-session momentum ranking, 20-session time exit, and 20% NAV per position with a maximum of three positions.

This candidate beats the current baseline in the recent holdout and remains profitable at 0.75% round-trip cost. At 20% per position, its tested maximum drawdown is -36.64% over the available full sample and -21.42% in the recent holdout.

However, the 2008 crisis is missing, the price sample begins in 2011, and the 94-trade recent portfolio holdout is not enough to establish live reliability. **Recommendation: paper-trading / forward observation only. Do not deploy to the live scanner yet.**

No production code, Streamlit deployment, Short-Term scanner, Momentum scanner, or Long-Term scanner was changed.
