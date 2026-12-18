# Independent Swing Edge Research — V1

Status: protocol defined; historical run not yet executed.
Branch: research/swing-edge-v1
Isolation: research branch only. Do not change app.py, pages/3_Momentum_Monitor.py, the Long-Term Stock Tracker, or any deployed app.

## Objective
Test whether a 2–8 week swing process can identify emerging leaders earlier and enter them with better expectancy than standalone candle patterns. The existing Momentum App and Long-Term Stock Tracker remain the user's active tools and are not replaced or modified.

## Strategies to compare
A. Existing momentum context: reproduce the Momentum Monitor's month-end 6M/12M volatility-adjusted ranking, top-30 cohort, trend and strength filters as a benchmark where historical inputs permit.
B. Bullish engulfing + volume: bullish real body engulfs prior real body; close above open; volume >= 1.5x the average of the prior 20 completed sessions; test without and with trend context.
C. Early momentum watch: improving cross-sectional relative-strength rank, positive 3M/6M relative performance versus the available Nifty 200 universe, rising 50DMA, price above 50DMA, and tightening recent range. These are candidate features, not assumed edge.
D. Combined: early momentum watch followed by a bullish engulfing/volume or high-volume breakout entry trigger.
E. Ignition alert: unusual volume and range expansion with improving relative strength. It is an alert/event label, never an automatic chase entry.

## Execution and evaluation
- Signal is known only after the completed daily close; entry is next session open.
- Use conservative OHLC stop handling; if stop and target are both touched in one bar, assume stop first.
- Test 10, 20 and 40 session outcomes and a 2–8 week exit variant.
- Compare fixed holding periods, 50% partial profit-taking with a runner, and momentum-based runner exits as separate variants.
- Include estimated round-trip costs and slippage stress tests; do not optimize on the final holdout.
- Report trade count, win rate, expectancy, median return, profit factor, max drawdown from a true concurrent portfolio simulation, MAE/MFE, holding time, year-by-year and market-regime results.
- Report missed major winners and false positives, including BSE-like ignition cases.
- Do not infer a strategy is robust from a small sample or a single strong year.

## Data limitations
Initial universe is the current Nifty 200 available from the existing data helper. Unless historical constituent membership is reconstructed, results have survivorship/constituent bias. F&O eligibility must not be applied retrospectively unless explicitly treated as a separate sensitivity test. Missing symbols, corporate actions, delistings and incomplete history must be reported.

## Promotion gate
No live scanner or active app changes. A strategy can be considered for a paper-trading stage only after adequate sample size, positive net expectancy, acceptable drawdown, consistency across years/regimes, and an untouched out-of-sample period. Passing historical tests does not guarantee future performance.

## First implementation sequence
1. Audit existing data access, historical coverage, and the Momentum Monitor's exact ranking/eligibility logic.
2. Build a research-only daily feature/event dataset with explicit signal timestamps.
3. Compare A–D on identical dates and symbols; separately audit E for early-warning lead time and chase risk.
4. Validate execution, costs, portfolio overlap, and holdout results before considering any UI.
