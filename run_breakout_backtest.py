

import time
from pathlib import Path

import pandas as pd

from breakout_engine import (
    backtest_symbol,
    summarize_results
)


# ==========================================================
# BREAKOUT RESEARCH RUNNER V1
# Reads historical audit CSVs
# Does not download data again
# ==========================================================

INPUT_DIR = Path("historical_data_audit_results")

OUTPUT_DIR = Path("breakout_research_results")

MIN_TRADES_FOR_RANKING = 30

REQUEST_DELAY_SECONDS = 0.05

# Set to 5 for a quick pilot.
# Set to 200 for the full available universe.
MAX_STOCKS = 200


# ==========================================================
# MAIN
# ==========================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n======================================")
    print("BREAKOUT RESEARCH BACKTEST V1")
    print("======================================")

    if not INPUT_DIR.exists():

        raise FileNotFoundError(
            f"Historical data folder not found: {INPUT_DIR}"
        )

    files = sorted(
        INPUT_DIR.glob("*_daily_history.csv")
    )

    if not files:

        raise FileNotFoundError(
            "No historical daily CSV files found. "
            "Run Historical Data Audit first."
        )

    files = files[:MAX_STOCKS]

    print("Historical files found:", len(files))

    all_trades = []

    stock_results = []

    # ------------------------------------------
    # PROCESS STOCKS
    # ------------------------------------------

    for count, file_path in enumerate(
        files,
        start=1
    ):

        symbol = file_path.name.replace(
            "_daily_history.csv",
            ""
        )

        print("\n--------------------------------------")

        print(
            f"[{count}/{len(files)}] "
            f"Processing {symbol}"
        )

        try:

            df = pd.read_csv(
                file_path,
                parse_dates=["Date"]
            )

            if df.empty:

                raise ValueError(
                    "Historical CSV is empty"
                )

            trades = backtest_symbol(
                symbol,
                df
            )

            all_trades.extend(trades)

            stock_results.append({

                "Symbol": symbol,

                "Status": "PASS",

                "Candles": len(df),

                "First Date": df["Date"].min(),

                "Last Date": df["Date"].max(),

                "Trades Generated": len(trades),

                "Error": ""
            })

            print(
                "Candles:",
                len(df),
                "| Trades:",
                len(trades)
            )

        except Exception as error:

            print(
                f"FAILED {symbol}: {error}"
            )

            stock_results.append({

                "Symbol": symbol,

                "Status": "FAIL",

                "Candles": 0,

                "First Date": "",

                "Last Date": "",

                "Trades Generated": 0,

                "Error": str(error)
            })

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    # ------------------------------------------
    # SAVE STOCK PROCESSING SUMMARY
    # ------------------------------------------

    pd.DataFrame(
        stock_results
    ).to_csv(
        OUTPUT_DIR / "breakout_stock_processing.csv",
        index=False
    )

    # ------------------------------------------
    # SAVE INDIVIDUAL TRADES
    # ------------------------------------------

    trades_df = pd.DataFrame(
        all_trades
    )

    if trades_df.empty:

        trades_df.to_csv(
            OUTPUT_DIR / "breakout_all_trades.csv",
            index=False
        )

        raise RuntimeError(
            "No breakout trades generated. "
            "Check historical data and signal conditions."
        )

    trades_df.to_csv(
        OUTPUT_DIR / "breakout_all_trades.csv",
        index=False
    )

    # ------------------------------------------
    # BUILD RANKED SUMMARY
    # ------------------------------------------

    summary_df = summarize_results(
        trades_df
    )

    summary_df.to_csv(
        OUTPUT_DIR / "breakout_ranked_results.csv",
        index=False
    )

    # ------------------------------------------
    # FILTER RESULTS WITH SUFFICIENT SAMPLE
    # ------------------------------------------

    reliable_sample = summary_df[
        summary_df["Trades"]
        >= MIN_TRADES_FOR_RANKING
    ].copy()

    reliable_sample.to_csv(
        OUTPUT_DIR / "breakout_results_min_30_trades.csv",
        index=False
    )

    # ------------------------------------------
    # FINAL REPORT
    # ------------------------------------------

    stock_df = pd.DataFrame(
        stock_results
    )

    print("\n======================================")
    print("BREAKOUT RESEARCH COMPLETED")
    print("======================================")

    print("Stocks processed:", len(stock_df))

    print(
        "Stocks successful:",
        int((stock_df["Status"] == "PASS").sum())
    )

    print(
        "Stocks failed:",
        int((stock_df["Status"] == "FAIL").sum())
    )

    print("Total trades:", len(trades_df))

    print("Total configurations:", len(summary_df))

    print(
        "Configurations with 30+ trades:",
        len(reliable_sample)
    )

    print("\nTOP 20 CONFIGURATIONS")

    if not reliable_sample.empty:

        print(
            reliable_sample.head(20).to_string(
                index=False
            )
        )

    else:

        print(
            "No configuration has reached "
            "the minimum 30-trade sample."
        )

    print("\nReports saved in:", OUTPUT_DIR)

    print("====================================")


if __name__ == "__main__":

    main()
