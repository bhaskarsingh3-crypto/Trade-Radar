
import pandas as pd
from pathlib import Path

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks

from pattern_backtest import (
    backtest_vcp,
    vcp_performance_report
)


# =====================================
# BACKTEST SETTINGS
# =====================================

HISTORY_DAYS = 1095
HOLDING_PERIODS = (3, 5, 10)

ROUND_TRIP_COST_PCT = 0.25

OUTPUT_DIR = Path("vcp_backtest_results")
OUTPUT_DIR.mkdir(exist_ok=True)


# =====================================
# MAIN BACKTEST
# =====================================

def main():

    print("\nStarting Nifty 200 VCP Backtest...")

    # Connect to Zerodha
    kite, profile = connect_zerodha()

    if kite is None:
        print("ERROR: Zerodha connection failed.")
        return

    print("Zerodha connected successfully.")

    # Load Nifty 200 stocks
    stocks = get_nifty200_stocks()

    print(f"Loaded {len(stocks)} Nifty 200 stocks.")

    all_trades = []
    diagnostic_totals = {
        "confirmed_signals": 0,
        "cooldown_skipped": 0,
        "invalid_entry_price": 0,
        "invalid_signal_values": 0,
        "no_valid_stops": 0,
        "accepted_signals": 0
    }
    failed_stocks = []

    # Process each stock
    for index, symbol in enumerate(stocks, start=1):

        print(
            f"\n[{index}/{len(stocks)}] "
            f"Processing {symbol}..."
        )

        try:

            token = get_instrument_token(kite, symbol)

            if token is None:
                print("Instrument token not found.")
                failed_stocks.append(symbol)
                continue

            candles = get_historical_data(
                kite,
                token,
                interval="day",
                days=HISTORY_DAYS
            )

            df = pd.DataFrame(candles)

            if df.empty:
                print("No historical data available.")
                failed_stocks.append(symbol)
                continue

            trades = backtest_vcp(
                df,
                horizons=HOLDING_PERIODS,
                round_trip_cost_pct=ROUND_TRIP_COST_PCT
            )
            stock_diagnostics = trades.attrs.get(
                "diagnostics", {}
            )

            for key in diagnostic_totals:
                diagnostic_totals[key] += stock_diagnostics.get(
                    key, 0
                )

            if not trades.empty:

                trades["Symbol"] = symbol
                all_trades.append(trades)

                print(
                    f"VCP trades found: {len(trades)}"
                )

            else:
                print("No confirmed VCP trades.")

        except Exception as e:

            print(f"Failed: {symbol} - {e}")
            failed_stocks.append(symbol)

        # =====================================
    # SAVE BACKTEST RESULTS
    # =====================================

    print("\n========== TOTAL NIFTY 200 VCP DIAGNOSTICS ==========")

    for key, value in diagnostic_totals.items():
        print(f"{key}: {value}")

    print("====================================================\n")

    if all_trades:

        combined_trades = pd.concat(
            all_trades,
            ignore_index=True
        )

        trades_file = (
            OUTPUT_DIR / "vcp_trades.csv"
        )

        combined_trades.to_csv(
            trades_file,
            index=False
        )

        summary = vcp_performance_report(
            combined_trades
        )

        summary_file = (
            OUTPUT_DIR / "vcp_performance_summary.csv"
        )

        summary.to_csv(
            summary_file,
            index=False
        )

        print("\n========== BACKTEST COMPLETED ==========")

        print(
            f"Total trades: {len(combined_trades)}"
        )

        print("\nPerformance Summary:")

        print(summary.to_string(index=False))

    else:

        print("\nNo confirmed VCP trades found.")

    # Save failed stocks
    if failed_stocks:

        failed_file = (
            OUTPUT_DIR / "failed_stocks.csv"
        )

        pd.DataFrame({
            "Symbol": failed_stocks
        }).to_csv(
            failed_file,
            index=False
        )

        print(
            f"\nStocks with failures: "
            f"{len(failed_stocks)}"
        )

    print(
        f"\nResults saved in: {OUTPUT_DIR}"
    )


# =====================================
# SCRIPT ENTRY POINT
# =====================================

if __name__ == "__main__":
    main()
