

import pandas as pd
from pathlib import Path

from zerodha_data import (
    connect_zerodha,
    get_historical_data
)

from instruments import get_instrument_token

from flat_base_backtest import (
    backtest_flat_base,
    flat_base_performance_report
)


# ==========================================
# FLAT BASE HISTORICAL BACKTEST RUNNER
# VERSION 1
# ==========================================

HISTORY_DAYS = 1825

HOLDING_PERIODS = (5, 10, 20, 40)

ROUND_TRIP_COST_PCT = 0.25

OUTPUT_DIR = Path("flat_base_backtest_results")


# ==========================================
# FIXED 15-STOCK PILOT BASKET
# ==========================================

PILOT_STOCKS = [
    "HDFCBANK",
    "SBIN",
    "RELIANCE",
    "INFY",
    "LT",
    "BHARTIARTL",
    "SUNPHARMA",
    "MARUTI",
    "ITC",
    "HINDALCO",
    "ULTRACEMCO",
    "POWERGRID",
    "DLF",
    "TITAN",
    "ADANIPORTS"
]


# ==========================================
# 1. MAIN BACKTEST
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n====================================")
    print("FLAT BASE HISTORICAL BACKTEST")
    print("====================================")

    print("Stocks:", len(PILOT_STOCKS))
    print("Historical days:", HISTORY_DAYS)
    print("Holding periods:", HOLDING_PERIODS)
    print("Round-trip cost:", ROUND_TRIP_COST_PCT, "%")

    # Connect to Zerodha
    print("\nConnecting to Zerodha...")

    kite, profile = connect_zerodha()

    if kite is None:
        print("ERROR: Zerodha connection failed.")
        return

    print("Zerodha connected successfully.")

    all_trades = []
    all_stock_summaries = []
    failed_stocks = []

    # ==================================
    # PROCESS EACH STOCK
    # ==================================

    for index, symbol in enumerate(
        PILOT_STOCKS,
        start=1
    ):

        print(
            f"\n[{index}/{len(PILOT_STOCKS)}] "
            f"Processing {symbol}..."
        )

        try:

            token = get_instrument_token(
                kite,
                symbol
            )

            if token is None:

                print("Instrument token not found.")

                failed_stocks.append({
                    "Symbol": symbol,
                    "Error": "Instrument token not found"
                })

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

                failed_stocks.append({
                    "Symbol": symbol,
                    "Error": "No historical data"
                })

                continue

            # Run historical backtest
            trades = backtest_flat_base(
                df,
                horizons=HOLDING_PERIODS,
                round_trip_cost_pct=ROUND_TRIP_COST_PCT
            )

            if trades.empty:

                print("No qualifying trades found.")

                continue

            trades.insert(
                0,
                "Symbol",
                symbol
            )

            all_trades.append(trades)

            summary = flat_base_performance_report(
                trades
            )

            if not summary.empty:

                summary.insert(
                    0,
                    "Symbol",
                    symbol
                )

                all_stock_summaries.append(summary)

            print(
                f"{symbol}: {len(trades)} simulated trades"
            )

        except Exception as error:

            print(
                f"ERROR processing {symbol}: {error}"
            )

            failed_stocks.append({
                "Symbol": symbol,
                "Error": str(error)
            })

    # ==================================
    # COMBINE TRADE RESULTS
    # ==================================

    if all_trades:

        combined_trades = pd.concat(
            all_trades,
            ignore_index=True
        )

    else:

        combined_trades = pd.DataFrame()

    # ==================================
    # COMBINE STOCK SUMMARIES
    # ==================================

    if all_stock_summaries:

        stock_summary = pd.concat(
            all_stock_summaries,
            ignore_index=True
        )

    else:

        stock_summary = pd.DataFrame()

    # ==================================
    # OVERALL PERFORMANCE
    # ==================================

    if not combined_trades.empty:

        overall_summary = flat_base_performance_report(
            combined_trades
        )

    else:

        overall_summary = pd.DataFrame()

    # ==================================
    # SAVE RESULTS
    # ==================================

    combined_trades.to_csv(
        OUTPUT_DIR / "flat_base_trades.csv",
        index=False
    )

    overall_summary.to_csv(
        OUTPUT_DIR / "flat_base_overall_summary.csv",
        index=False
    )

    stock_summary.to_csv(
        OUTPUT_DIR / "flat_base_stock_summary.csv",
        index=False
    )

    pd.DataFrame(failed_stocks).to_csv(
        OUTPUT_DIR / "flat_base_failures.csv",
        index=False
    )

    # ==================================
    # FINAL REPORT
    # ==================================

    print("\n====================================")
    print("FLAT BASE BACKTEST COMPLETED")
    print("====================================")

    print("Stocks attempted:", len(PILOT_STOCKS))
    print(
        "Stocks with errors:",
        len(failed_stocks)
    )

    print(
        "Total simulated trades:",
        len(combined_trades)
    )

    if not overall_summary.empty:

        print("\nOVERALL PERFORMANCE:")

        print(
            overall_summary.to_string(
                index=False
            )
        )

    if failed_stocks:

        print("\nFAILED STOCKS:")

        for item in failed_stocks:

            print(
                item["Symbol"],
                "-",
                item["Error"]
            )

    print("\nCSV files saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
