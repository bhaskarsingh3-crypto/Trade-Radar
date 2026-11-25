
import pandas as pd

from zerodha_data import (
    connect_zerodha,
    get_historical_data
)

from instruments import get_instrument_token

from swing_backtest import (
    prepare_backtest_data,
    detect_breakout_signals,
    run_breakout_backtest,
    breakout_performance_report
)


def run_real_test():

    print("Connecting to Zerodha...")

    kite, profile = connect_zerodha()

    if kite is None:
        print("ZERODHA CONNECTION FAILED")
        return

    print("Zerodha connected successfully")

    symbol = "HINDALCO"

    print("Finding instrument token...")

    token = get_instrument_token(kite, symbol)

    if token is None:
        print("Instrument token not found")
        return

    print("Instrument token:", token)

    print("Downloading historical data...")

    candles = get_historical_data(
        kite,
        token,
        interval="day",
        days=2000
    )

    if not candles:
        print("No historical data received")
        return

    print("Candles downloaded:", len(candles))

    df = pd.DataFrame(candles)

    print("Preparing backtest data...")

    prepared = prepare_backtest_data(df)

    if prepared is None:
        print("Data preparation failed")
        return

    signals = detect_breakout_signals(prepared)

    signal_count = int(
        signals["Breakout_Signal"].sum()
    )

    print("Breakout signals found:", signal_count)

    print("Running backtest...")

    trades = run_breakout_backtest(
        df,
        target_r=1.5,
        max_risk=500
    )

    report = breakout_performance_report(trades)

    print("\nBACKTEST RESULTS")
    print("----------------")

    for key, value in report.items():
        print(f"{key}: {value}")

    if not trades.empty:
        print("\nRECENT TRADES")
        print(trades.tail(10).to_string(index=False))


if __name__ == "__main__":
    run_real_test()
