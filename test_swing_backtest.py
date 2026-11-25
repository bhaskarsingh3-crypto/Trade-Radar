
import pandas as pd
import swing_backtest


def create_test_data(scenario):
    dates = pd.date_range(
        start="2025-01-01",
        periods=90,
        freq="B"
    )

    data = pd.DataFrame({
        "date": dates,
        "open": [100.0] * 90,
        "high": [101.0] * 90,
        "low": [99.0] * 90,
        "close": [100.0] * 90,
        "volume": [1000] * 90
    })

    # Breakout signal on day 70
    data.loc[70, "open"] = 100.0
    data.loc[70, "high"] = 103.0
    data.loc[70, "low"] = 100.5
    data.loc[70, "close"] = 102.0
    data.loc[70, "volume"] = 2000

    # Next day entry
    data.loc[71, "open"] = 102.5
    data.loc[71, "high"] = 103.0
    data.loc[71, "low"] = 102.0
    data.loc[71, "close"] = 102.5

    if scenario == "STOP":
        data.loc[71, "low"] = 99.5

    elif scenario == "GAP_DOWN":
        data.loc[71, "open"] = 100.5

    elif scenario == "TIME_EXIT":
        for i in range(71, 81):
            data.loc[i, "open"] = 102.5
            data.loc[i, "high"] = 104.0
            data.loc[i, "low"] = 101.0
            data.loc[i, "close"] = 102.5

    return data


# TEST 1: Stop-loss hit
stop_trades = swing_backtest.run_breakout_backtest(
    create_test_data("STOP"),
    target_r=1.5,
    max_risk=500
)

assert not stop_trades.empty, "Stop test failed"
assert stop_trades.iloc[0]["Total P&L"] < 0

print("PASS: Stop-loss test")


# TEST 2: Gap-down below resistance
gap_trades = swing_backtest.run_breakout_backtest(
    create_test_data("GAP_DOWN"),
    target_r=1.5,
    max_risk=500
)

assert gap_trades.empty, "Gap-down trade should be cancelled"

print("PASS: Gap-down cancellation test")


# TEST 3: Exit after 10 trading sessions
time_trades = swing_backtest.run_breakout_backtest(
    create_test_data("TIME_EXIT"),
    target_r=1.5,
    max_risk=500
)

assert not time_trades.empty, "Time exit test failed"
assert time_trades.iloc[0]["Holding Days"] == 10

print("PASS: 10-day time exit test")

print("\nALL THREE ADDITIONAL TESTS PASSED.")
