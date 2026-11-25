

import swing_backtest

required_functions = [
    "prepare_backtest_data",
    "detect_breakout_signals",
    "simulate_breakout_trade",
    "run_breakout_backtest",
    "breakout_performance_report",
]

for function_name in required_functions:
    function = getattr(swing_backtest, function_name, None)

    if not callable(function):
        raise RuntimeError(
            f"Missing or invalid function: {function_name}"
        )

print("SUCCESS: Swing backtest module loaded.")
print("All five required functions are available.")
