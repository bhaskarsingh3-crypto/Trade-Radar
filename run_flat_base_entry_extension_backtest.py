

import pandas as pd
from pathlib import Path

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token

from flat_base_entry_extension_backtest import (
    backtest_entry_extension,
    entry_extension_performance_report,
)


# ==========================================
# FLAT BASE ENTRY EXTENSION EXPERIMENT
# VERSION 1
# ==========================================

HISTORY_DAYS = 1825

HORIZONS = (5, 10, 20, 40)

ROUND_TRIP_COST_PCT = 0.25

PILOT_STOCKS = [

PILOT_STOCKS = [
    # Original 15 stocks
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
    "ADANIPORTS",

    # Additional banking and financial stocks
    "ICICIBANK",
    "AXISBANK",
    "KOTAKBANK",
    "INDUSINDBK",
    "BANKBARODA",
    "CANBK",
    "PNB",
    "BAJFINANCE",
    "BAJAJFINSV",

    # Additional IT stocks
    "TCS",
    "HCLTECH",
    "WIPRO",
    "TECHM",
    "LTIM",

    # Energy and utilities
    "ONGC",
    "COALINDIA",
    "NTPC",
    "BPCL",
    "IOC",
    "GAIL",
    "TATAPOWER",

    # Automobile stocks
    "M&M",
    "EICHERMOT",
    "BAJAJ-AUTO",
    "TVSMOTOR",

    # Consumer and retail
    "HINDUNILVR",
    "ASIANPAINT",
    "NESTLEIND",
    "TRENT",

    # Healthcare
    "CIPLA",
    "DRREDDY",
    "DIVISLAB",
    "APOLLOHOSP",

    # Industrial and defence
    "SIEMENS",
    "BEL",
]

OUTPUT_DIR = Path("flat_base_entry_extension_results")


def create_stock_summary(trades):

    if trades.empty:
        return pd.DataFrame()

    summaries = []

    group_columns = [
        "Symbol",
        "Entry Model",
        "Stop Model",
        "Holding Sessions",
    ]

    for keys, group in trades.groupby(group_columns):

        symbol, entry_model, stop_model, holding = keys

        wins = group[group["Net Return %"] > 0]
        losses = group[group["Net Return %"] <= 0]

        gross_wins = wins["Net Return %"].sum()
        gross_losses = abs(losses["Net Return %"].sum())

        profit_factor = (
            gross_wins / gross_losses
            if gross_losses > 0
            else None
        )

        summaries.append({
            "Symbol": symbol,
            "Entry Model": entry_model,
            "Stop Model": stop_model,
            "Holding Sessions": holding,
            "Total Trades": len(group),
            "Stopped Out": int(group["Stopped Out"].sum()),
            "Winning Trades": len(wins),
            "Losing Trades": len(losses),
            "Win Rate %": round(
                len(wins) / len(group) * 100, 2
            ),
            "Average Net Return %": round(
                group["Net Return %"].mean(), 2
            ),
            "Average Win %": round(
                wins["Net Return %"].mean(), 2
            ) if not wins.empty else 0,
            "Average Loss %": round(
                losses["Net Return %"].mean(), 2
            ) if not losses.empty else 0,
            "Profit Factor": round(
                profit_factor, 2
            ) if profit_factor is not None else None,
        })

    return pd.DataFrame(summaries)


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("STARTING FLAT BASE ENTRY EXTENSION EXPERIMENT")
    print("=" * 60)

    print("Stocks:", len(PILOT_STOCKS))
    print("History days:", HISTORY_DAYS)
    print("Holding periods:", HORIZONS)
    print("Transaction cost:", ROUND_TRIP_COST_PCT, "%")

    print("\nConnecting to Zerodha...")

    kite, profile = connect_zerodha()

    if kite is None:
        print("ZERODHA CONNECTION FAILED")
        return

    all_trades = []
    failures = []

    for number, symbol in enumerate(PILOT_STOCKS, start=1):

        print("\n" + "-" * 50)
        print(
            f"[{number}/{len(PILOT_STOCKS)}] Processing {symbol}"
        )

        try:

            token = get_instrument_token(kite, symbol)

            if not token:
                raise ValueError(
                    f"Instrument token not found for {symbol}"
                )

            historical_data = get_historical_data(
                kite,
                token,
                interval="day",
                days=HISTORY_DAYS
            )

            if historical_data is None or len(historical_data) == 0:
                print("No historical data available.")
                continue

            daily_df = pd.DataFrame(historical_data)

            if daily_df.empty:
                print("Empty historical dataframe.")
                continue

            print(
                "Historical candles:",
                len(daily_df)
            )

            trades = backtest_entry_extension(
                daily_df,
                horizons=HORIZONS,
                round_trip_cost_pct=ROUND_TRIP_COST_PCT
            )

            if trades.empty:
                print("No qualifying trades found.")
                continue

            trades["Symbol"] = symbol

            all_trades.append(trades)

            print(
                "Simulated trades:",
                len(trades)
            )

        except Exception as error:

            print(
                f"ERROR processing {symbol}: {error}"
            )

            failures.append({
                "Symbol": symbol,
                "Error": str(error),
            })

    # ======================================
    # COMBINE RESULTS
    # ======================================

    if all_trades:

        combined_trades = pd.concat(
            all_trades,
            ignore_index=True
        )

    else:

        combined_trades = pd.DataFrame()

    # ======================================
    # OVERALL SUMMARY
    # ======================================

    if not combined_trades.empty:

        overall_summary = entry_extension_performance_report(
            combined_trades
        )

        stock_summary = create_stock_summary(
            combined_trades
        )

    else:

        overall_summary = pd.DataFrame()
        stock_summary = pd.DataFrame()

    failures_df = pd.DataFrame(failures)

    # ======================================
    # SAVE CSV FILES
    # ======================================

    combined_trades.to_csv(
        OUTPUT_DIR / "entry_extension_trades.csv",
        index=False
    )

    overall_summary.to_csv(
        OUTPUT_DIR / "entry_extension_overall_summary.csv",
        index=False
    )

    stock_summary.to_csv(
        OUTPUT_DIR / "entry_extension_stock_summary.csv",
        index=False
    )

    failures_df.to_csv(
        OUTPUT_DIR / "entry_extension_failures.csv",
        index=False
    )

    # ======================================
    # FINAL REPORT
    # ======================================

    print("\n" + "=" * 60)
    print("ENTRY EXTENSION EXPERIMENT COMPLETED")
    print("=" * 60)

    print(
        "Stocks processed:",
        len(PILOT_STOCKS)
    )

    print(
        "Stocks with trades:",
        combined_trades["Symbol"].nunique()
        if not combined_trades.empty
        else 0
    )

    print(
        "Total simulated trades:",
        len(combined_trades)
    )

    print(
        "Stocks with errors:",
        len(failures_df)
    )

    print("\nResults saved in:")
    print(OUTPUT_DIR)

    print("\nGenerated files:")
    print("- entry_extension_trades.csv")
    print("- entry_extension_overall_summary.csv")
    print("- entry_extension_stock_summary.csv")
    print("- entry_extension_failures.csv")

    if not overall_summary.empty:

        print("\nOVERALL PERFORMANCE:")
        print(overall_summary.to_string(index=False))


if __name__ == "__main__":
    main()
