
import pandas as pd
from pathlib import Path

from zerodha_data import (
    connect_zerodha,
    get_historical_data
)

from instruments import get_instrument_token

from flat_base_quality_backtest import (
    backtest_flat_base_quality,
    flat_base_quality_performance_report,
    flat_base_quality_bucket_report
)


# ==========================================
# FLAT BASE QUALITY ANALYSIS
# PHASE 1 - 50 STOCK RESEARCH
# Independent research runner
# ==========================================

HISTORY_DAYS = 1825

HOLDING_PERIODS = (5, 10, 20, 40)

ROUND_TRIP_COST_PCT = 0.25

OUTPUT_DIR = Path(
    "flat_base_quality_results"
)


# ==========================================
# FIXED 50-STOCK RESEARCH BASKET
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
    "ADANIPORTS",

    "ICICIBANK",
    "AXISBANK",
    "KOTAKBANK",
    "INDUSINDBK",
    "BANKBARODA",
    "CANBK",
    "PNB",
    "BAJFINANCE",
    "BAJAJFINSV",

    "TCS",
    "HCLTECH",
    "WIPRO",
    "TECHM",
    "LTIM",

    "ONGC",
    "COALINDIA",
    "NTPC",
    "BPCL",
    "IOC",
    "GAIL",
    "TATAPOWER",

    "M&M",
    "EICHERMOT",
    "BAJAJ-AUTO",
    "TVSMOTOR",

    "HINDUNILVR",
    "ASIANPAINT",
    "NESTLEIND",
    "TRENT",

    "CIPLA",
    "DRREDDY",
    "DIVISLAB",
    "APOLLOHOSP",

    "SIEMENS",
    "BEL"
]


# ==========================================
# 1. OVERALL PERFORMANCE SUMMARY
# ==========================================

def create_overall_summary(trades):

    if trades is None or trades.empty:
        return pd.DataFrame()

    results = []

    grouped = trades.groupby(
        [
            "Base Duration Weeks",
            "Stop Model",
            "Holding Sessions"
        ]
    )

    for (
        base_length,
        model,
        horizon
    ), group in grouped:

        returns = group["Net Return %"]

        winners = returns[returns > 0]
        losers = returns[returns <= 0]

        gross_profit = winners.sum()
        gross_loss = abs(losers.sum())

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else None
        )

        results.append({
            "Base Duration Weeks": base_length,
            "Stop Model": model,
            "Holding Sessions": horizon,
            "Total Trades": len(group),
            "Winning Trades": len(winners),
            "Losing Trades": len(losers),
            "Stopped Out": int(group["Stopped Out"].sum()),
            "Win Rate %": round(
                len(winners) / len(group) * 100, 2
            ),
            "Average Return %": round(returns.mean(), 2),
            "Profit Factor": (
                round(profit_factor, 2)
                if profit_factor is not None
                else None
            )
        })

    return pd.DataFrame(results)


# ==========================================
# 2. MAIN ANALYSIS
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n====================================")
    print("FLAT BASE QUALITY ANALYSIS")
    print("PHASE 1 - 50 STOCK RESEARCH")
    print("====================================")

    print("Stocks:", len(PILOT_STOCKS))
    print("Historical days:", HISTORY_DAYS)
    print("Holding periods:", HOLDING_PERIODS)
    print(
        "Round-trip cost:",
        ROUND_TRIP_COST_PCT,
        "%"
    )

    print("\nConnecting to Zerodha...")

    kite, profile = connect_zerodha()

    if kite is None:

        print("ERROR: Zerodha connection failed.")
        return

    print("Zerodha connected successfully.")

    all_trades = []
    all_stock_summaries = []
    failed_stocks = []
    no_trade_stocks = []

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

            # Run independent quality backtest.
            trades = backtest_flat_base_quality(
                df,
                horizons=HOLDING_PERIODS,
                round_trip_cost_pct=ROUND_TRIP_COST_PCT
            )

            if trades.empty:

                print("No qualifying trades found.")

                no_trade_stocks.append({
                    "Symbol": symbol,
                    "Result": "No qualifying trades"
                })

                continue

            trades.insert(
                0,
                "Symbol",
                symbol
            )

            all_trades.append(trades)

            # Stock-wise performance.
            summary = flat_base_quality_performance_report(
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
                f"{symbol}: "
                f"{len(trades)} simulated trades"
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
    # GENERATE REPORTS
    # ==================================

    overall_summary = create_overall_summary(
        combined_trades
    )

    duration_summary = (
        flat_base_quality_performance_report(
            combined_trades
        )
    )

    quality_bucket_summary = (
        flat_base_quality_bucket_report(
            combined_trades
        )
    )

    # ==================================
    # SAVE CSV RESULTS
    # ==================================

    combined_trades.to_csv(
        OUTPUT_DIR / "quality_trades.csv",
        index=False
    )

    overall_summary.to_csv(
        OUTPUT_DIR / "quality_overall_summary.csv",
        index=False
    )

    duration_summary.to_csv(
        OUTPUT_DIR / "quality_duration_summary.csv",
        index=False
    )

    quality_bucket_summary.to_csv(
        OUTPUT_DIR / "quality_bucket_summary.csv",
        index=False
    )

    stock_summary.to_csv(
        OUTPUT_DIR / "quality_stock_summary.csv",
        index=False
    )

    pd.DataFrame(failed_stocks).to_csv(
        OUTPUT_DIR / "quality_failures.csv",
        index=False
    )

    pd.DataFrame(no_trade_stocks).to_csv(
        OUTPUT_DIR / "quality_no_trade_stocks.csv",
        index=False
    )

    # ==================================
    # FINAL REPORT
    # ==================================

    print("\n====================================")
    print("QUALITY ANALYSIS COMPLETED")
    print("====================================")

    print(
        "Stocks attempted:",
        len(PILOT_STOCKS)
    )

    print(
        "Stocks with errors:",
        len(failed_stocks)
    )

    print(
        "Stocks without trades:",
        len(no_trade_stocks)
    )

    print(
        "Stocks with trades:",
        len(all_trades)
    )

    print(
        "Total simulated trade records:",
        len(combined_trades)
    )

    if not overall_summary.empty:

        print("\nOVERALL PERFORMANCE:")

        print(
            overall_summary.to_string(
                index=False
            )
        )

    if not duration_summary.empty:

        print("\nBASE DURATION PERFORMANCE:")

        print(
            duration_summary.to_string(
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

    print(
        "\nCSV files saved in:",
        OUTPUT_DIR
    )


if __name__ == "__main__":
    main()

