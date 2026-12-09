
import time
from pathlib import Path

import pandas as pd

from breakout_engine import (
    backtest_symbol,
    summarize_results
)


# ==========================================================
# BREAKOUT RESEARCH RUNNER V2
# Incremental saving + resume support
# ==========================================================

INPUT_DIR = Path("historical_data_audit_results")

OUTPUT_DIR = Path("breakout_research_results")

CHECKPOINT_DIR = OUTPUT_DIR / "per_stock_trades"

CHECKPOINT_FILE = OUTPUT_DIR / "stock_processing_checkpoint.csv"

MIN_TRADES_FOR_RANKING = 30

REQUEST_DELAY_SECONDS = 0.05

MAX_STOCKS = 200


# ==========================================================
# ATOMIC CSV SAVE
# ==========================================================

def save_csv_safely(df, path):

    path = Path(path)

    temp_path = path.with_name(
        path.name + ".tmp"
    )

    df.to_csv(
        temp_path,
        index=False
    )

    temp_path.replace(path)


# ==========================================================
# SAVE STOCK CHECKPOINT
# ==========================================================

def save_stock_checkpoint(stock_results):

    stock_df = pd.DataFrame(
        list(stock_results.values())
    )

    save_csv_safely(
        stock_df,
        CHECKPOINT_FILE
    )

    save_csv_safely(
        stock_df,
        OUTPUT_DIR / "breakout_stock_processing.csv"
    )


# ==========================================================
# LOAD PREVIOUS CHECKPOINT
# ==========================================================

def load_stock_checkpoint():

    if not CHECKPOINT_FILE.exists():

        return {}

    df = pd.read_csv(
        CHECKPOINT_FILE
    )

    if df.empty:
        return {}

    results = {}

    for record in df.to_dict("records"):

        results[record["Symbol"]] = record

    return results


# ==========================================================
# MAIN
# ==========================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n======================================")
    print("BREAKOUT RESEARCH BACKTEST V2")
    print("CHECKPOINT + RESUME ENABLED")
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

    stock_results = load_stock_checkpoint()

    completed_symbols = {
        symbol
        for symbol, result in stock_results.items()
        if result.get("Status") == "PASS"
    }

    print("Historical files found:", len(files))

    print(
        "Previously completed stocks:",
        len(completed_symbols)
    )

    remaining = [
        f for f in files
        if f.name.replace(
            "_daily_history.csv", ""
        ) not in completed_symbols
    ]

    print(
        "Stocks remaining:",
        len(remaining)
    )

    # ------------------------------------------
    # PROCESS REMAINING STOCKS
    # ------------------------------------------

    for count, file_path in enumerate(
        remaining,
        start=1
    ):

        symbol = file_path.name.replace(
            "_daily_history.csv",
            ""
        )

        print("\n--------------------------------------")

        print(
            f"[{count}/{len(remaining)}] "
            f"Processing {symbol}"
        )

        trade_file = (
            CHECKPOINT_DIR
            / f"{symbol}_trades.csv"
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

            # Save this stock's trades FIRST.
            # The stock is marked PASS only afterward.

            stock_trades_df = pd.DataFrame(
                trades
            )

            if not stock_trades_df.empty:

                save_csv_safely(
                    stock_trades_df,
                    trade_file
                )

            elif trade_file.exists():

                trade_file.unlink()

            stock_results[symbol] = {

                "Symbol": symbol,

                "Status": "PASS",

                "Candles": len(df),

                "First Date": df["Date"].min(),

                "Last Date": df["Date"].max(),

                "Trades Generated": len(trades),

                "Error": ""
            }

            print(
                "Candles:",
                len(df),
                "| Trades:",
                len(trades)
            )

            print(
                "Saving checkpoint for:",
                symbol
            )

        except Exception as error:

            print(
                f"FAILED {symbol}: {error}"
            )

            if trade_file.exists():
                trade_file.unlink()

            stock_results[symbol] = {

                "Symbol": symbol,

                "Status": "FAIL",

                "Candles": 0,

                "First Date": "",

                "Last Date": "",

                "Trades Generated": 0,

                "Error": str(error)
            }

        # Save status after EVERY stock.
        save_stock_checkpoint(
            stock_results
        )

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    # ------------------------------------------
    # REBUILD ALL TRADES FROM CHECKPOINTS
    # ------------------------------------------

    print("\nRebuilding combined trade report...")

    trade_files = sorted(
        CHECKPOINT_DIR.glob("*_trades.csv")
    )

    all_trades = []

    for trade_path in trade_files:

        try:

            df = pd.read_csv(
                trade_path
            )

            if not df.empty:
                all_trades.append(df)

        except Exception as error:

            print(
                f"Could not read {trade_path.name}: {error}"
            )

    if all_trades:

        trades_df = pd.concat(
            all_trades,
            ignore_index=True
        )

    else:

        trades_df = pd.DataFrame()

    save_csv_safely(
        trades_df,
        OUTPUT_DIR / "breakout_all_trades.csv"
    )

    # ------------------------------------------
    # FINAL STOCK SUMMARY
    # ------------------------------------------

    stock_df = pd.DataFrame(
        list(stock_results.values())
    )

    save_csv_safely(
        stock_df,
        OUTPUT_DIR / "breakout_stock_processing.csv"
    )

    # ------------------------------------------
    # BUILD RANKED SUMMARY
    # ------------------------------------------

    if trades_df.empty:

        raise RuntimeError(
            "No breakout trades generated. "
            "Check historical data and signal conditions."
        )

    summary_df = summarize_results(
        trades_df
    )

    save_csv_safely(
        summary_df,
        OUTPUT_DIR / "breakout_ranked_results.csv"
    )

    # ------------------------------------------
    # FILTER RELIABLE SAMPLE
    # ------------------------------------------

    reliable_sample = summary_df[
        summary_df["Trades"]
        >= MIN_TRADES_FOR_RANKING
    ].copy()

    save_csv_safely(
        reliable_sample,
        OUTPUT_DIR / "breakout_results_min_30_trades.csv"
    )

    # ------------------------------------------
    # FINAL REPORT
    # ------------------------------------------

    print("\n======================================")
    print("BREAKOUT RESEARCH COMPLETED")
    print("======================================")

    print(
        "Stocks processed:",
        len(stock_df)
    )

    print(
        "Stocks successful:",
        int((stock_df["Status"] == "PASS").sum())
    )

    print(
        "Stocks failed:",
        int((stock_df["Status"] == "FAIL").sum())
    )

    print(
        "Total trades:",
        len(trades_df)
    )

    print(
        "Total configurations:",
        len(summary_df)
    )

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
