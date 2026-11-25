
import pandas as pd
import swing_backtest

# Create 80 days of sample stock data
dates = pd.date_range(
    start="2025-01-01",
    periods=80,
    freq="B"
)

data = pd.DataFrame({
    "date": dates,
    "open": [100.0] * 80,
    "high": [101.0] * 80,
    "low": [99.0] * 80,
    "close": [100.0] * 80,
    "volume": [1000] * 80
})

# Create one artificial breakout
data.loc[70, "open"] = 100.0
data.loc[70, "high"] = 103.0
data.loc[70, "low"] = 100.5
data.loc[70, "close"] = 102.0
data.loc[70, "volume"] = 2000

# Create a target-reaching candle
data.loc[71, "open"] = 102.5
data.loc[71, "high"] = 107.0
data.loc[71, "low"] = 102.0
data.loc[71, "close"] = 106.0
data.loc[71, "volume"] = 1500

# Prepare and test the data
prepared = swing_backtest.prepare_backtest_data(data)

assert prepared is not None
assert "EMA20" in prepared.columns
assert "ATR14" in prepared.columns
assert "Resistance20" in prepared.columns

# Detect breakout signals
signals = swing_backtest.detect_breakout_signals(prepared)

assert signals["Breakout_Signal"].any(), (
    "Sample breakout was not detected"
)

# Run the backtest
trades = swing_backtest.run_breakout_backtest(
    data,
    target_r=1.5,
    max_risk=500
)

assert trades is not None
assert not trades.empty, "No sample trades were generated"

# Generate performance report
report = swing_backtest.breakout_performance_report(trades)

print("SUCCESS: Sample breakout test passed.")
print("Number of trades:", len(trades))
print("Trade details:")
print(trades.to_string(index=False))
print("Performance report:")
print(report)
