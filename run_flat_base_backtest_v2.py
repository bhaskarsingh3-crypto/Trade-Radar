
import time
from pathlib import Path

import pandas as pd

from zerodha_data import (
    connect_zerodha,
    get_historical_data
)

from instruments import get_instrument_token
from universe import get_nifty200_stocks

from flat_base_backtest_v2 import (
    run_v5_historical_backtest
)


# ==========================================
# FLAT BASE V5 HISTORICAL BACKTEST
# FULL CURRENT NIFTY 200
# ==========================================

HISTORY_DAYS = 1825

HOLDING_PERIODS = (5, 10, 20, 40)

ROUND_TRIP_COST_PCT = 0.25

REQUEST_DELAY_SECONDS = 0.40

OUTPUT_DIR = Path("flat_base_backtest_v2_results")


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n====================================")
    print("FLAT BASE V5 HISTORICAL BACKTEST")
    print("FULL NIFTY 200")
    print("====================================")

    print("History days:", HISTORY_DAYS)
    print("Holding periods:", HOLDING_PERIODS)
    print("Round-trip cost:", ROUND_TRIP_COST_PCT, "%")

    # ======================================
    # LOAD NIFTY 200 UNIVERSE
    # ======================================

    print("\nLoading current Nifty 200 constituents...")

    try:

        nifty200_stocks = get_nifty200_stocks()

    except Exception as error:

        print("ERROR loading Nifty 200:", error)
        raise

    if len(nifty200_stocks) < 180:

        raise ValueError(
            f"Only {len(nifty200_stocks)} stocks loaded. "
            "Stopping to avoid an incomplete backtest."
        )

    print(
        f"Successfully loaded {len(nifty200_stocks)} stocks."
    )

    pd.DataFrame({
        "Symbol": nifty200_stocks
    }).to_csv(
        OUTPUT_DIR / "nifty200_universe_used.csv",
        index=False
    )

    # ======================================
    # CONNECT ZERODHA
    # ======================================

    print("\nConnecting to Zerodha...")

    kite, profile = connect_zerodha()

    if kite is None:

        raise RuntimeError(
            "Zerodha connection failed."
        )

    print("Zerodha connected.")

    stock_data = {}
    failures = []

    # ======================================
    # DOWNLOAD HISTORICAL DATA
    # ======================================

    total_stocks = len(nifty200_stocks)

    for index, symbol in enumerate(
        nifty200_stocks,
        start=1
    ):

        print(
            f"\n[{index}/{total_stocks}] "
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

                print(
                    f"SKIPPED {symbol}: token not found"
                )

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

                print(
                    f"SKIPPED {symbol}: no historical candles"
                )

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

        finally:

            time.sleep(REQUEST_DELAY_SECONDS)

    # ======================================
    # SAVE DOWNLOAD STATUS
    # ======================================

    print("\n====================================")
    print("DOWNLOAD SUMMARY")
    print("====================================")

    print("Nifty 200 constituents:", total_stocks)
    print("Successfully downloaded:", len(stock_data))
    print("Download failures:", len(failures))

    pd.DataFrame(failures).to_csv(
        OUTPUT_DIR / "v2_download_failures.csv",
        index=False
    )

    if len(stock_data) < 150:

        raise RuntimeError(
            f"Only {len(stock_data)} stocks downloaded. "
            "At least 150 are required for this expanded test."
        )

    # ======================================
    # RUN V5 HISTORICAL SIMULATION
    # ======================================

    print("\n====================================")
    print("RUNNING FULL NIFTY 200 SIMULATION")
    print("====================================")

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
    print("FULL NIFTY 200 BACKTEST COMPLETED")
    print("====================================")

    print("Nifty 200 stocks:", total_stocks)
    print("Stocks downloaded:", len(stock_data))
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
