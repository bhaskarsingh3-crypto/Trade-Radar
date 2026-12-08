

import time
from pathlib import Path

import pandas as pd

from zerodha_data import (
    connect_zerodha,
    get_historical_data
)

from instruments import get_instrument_token

from flat_base_backtest_v2 import (
    run_v5_historical_backtest
)


# ==========================================
# V2 BACKTEST RUNNER
# Pilot: 15 stocks
# ==========================================

HISTORY_DAYS = 1825

HOLDING_PERIODS = (5, 10, 20, 40)

ROUND_TRIP_COST_PCT = 0.25

REQUEST_DELAY_SECONDS = 0.40

OUTPUT_DIR = Path("flat_base_backtest_v2_results")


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


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n====================================")
    print("FLAT BASE V2 HISTORICAL BACKTEST")
    print("====================================")

    print("Stocks:", len(PILOT_STOCKS))
    print("History days:", HISTORY_DAYS)
    print("Holding periods:", HOLDING_PERIODS)
    print("Round-trip cost:", ROUND_TRIP_COST_PCT, "%")

    print("\nConnecting to Zerodha...")

    kite, profile = connect_zerodha()

    if kite is None:

        print("ERROR: Zerodha connection failed.")
        return

    print("Zerodha connected.")

    stock_data = {}
    failures = []

    # ======================================
    # DOWNLOAD HISTORICAL DATA
    # ======================================

    for index, symbol in enumerate(
        PILOT_STOCKS,
        start=1
    ):

        print(
            f"\n[{index}/{len(PILOT_STOCKS)}] "
            f"Downloading {symbol}..."
        )

        try:

            token = get_instrument_token(
                kite,
                symbol
            )

            if token is None:

                failures.append({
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

                failures.append({
                    "Symbol": symbol,
                    "Error": "No historical candles"
                })

                continue

            stock_data[symbol] = df

            print(
                f"{symbol}: {len(df)} candles downloaded"
            )

        except Exception as error:

            failures.append({
                "Symbol": symbol,
                "Error": str(error)
            })

            print(
                f"ERROR downloading {symbol}: {error}"
            )

        time.sleep(REQUEST_DELAY_SECONDS)

    # ======================================
    # RUN V5 BACKTEST
    # ======================================

    print("\n====================================")
    print("RUNNING V5 HISTORICAL SIMULATION")
    print("====================================")

    if not stock_data:

        print("No stock data downloaded.")
        return

    trades, summary, simulation_failures = (
        run_v5_historical_backtest(
            stock_data=stock_data,
            horizons=HOLDING_PERIODS,
            round_trip_cost_pct=ROUND_TRIP_COST_PCT
        )
    )

    # ======================================
    # COMBINE FAILURES
    # ======================================

    if (
        simulation_failures is not None
        and not simulation_failures.empty
    ):

        failures.extend(
            simulation_failures.to_dict("records")
        )

    # ======================================
    # SAVE REPORTS
    # ======================================

    trades.to_csv(
        OUTPUT_DIR / "v2_trades.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "v2_performance_summary.csv",
        index=False
    )

    pd.DataFrame(failures).to_csv(
        OUTPUT_DIR / "v2_failures.csv",
        index=False
    )

    # ======================================
    # FINAL REPORT
    # ======================================

    print("\n====================================")
    print("V2 BACKTEST COMPLETED")
    print("====================================")

    print("Stocks downloaded:", len(stock_data))
    print("Stocks in pilot:", len(PILOT_STOCKS))
    print("Trades:", len(trades))
    print("Failures:", len(failures))

    if not summary.empty:

        print("\nPERFORMANCE SUMMARY")

        print(
            summary.to_string(index=False)
        )

    else:

        print("\nNo qualifying trades were generated.")

    print("\nResults saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
