
import os
import time
from pathlib import Path

import pandas as pd

from breakout_engine import (
    backtest_symbol,
    summarize_results
)


# ==========================================================
# BREAKOUT RESEARCH RUNNER V3
# 50-stock batches + checkpoint + resume
# ==========================================================

INPUT_DIR = Path("historical_data_audit_results")

OUTPUT_ROOT = Path("breakout_research_results")

MIN_TRADES_FOR_RANKING = 30
REQUEST_DELAY_SECONDS = 0.05

MAX_STOCKS = 200
BATCH_SIZE = 50
TOTAL_BATCHES = 4


# Select batch using GitHub Actions environment variable.
BATCH_NUMBER = int(
    os.getenv("BREAKOUT_BATCH", "1")
)

if BATCH_NUMBER < 1 or BATCH_NUMBER > TOTAL_BATCHES:
    raise ValueError(
        f"BREAKOUT_BATCH must be between 1 and {TOTAL_BATCHES}"
    )


# Every batch has its own checkpoint and trade files.
OUTPUT_DIR = OUTPUT_ROOT / f"batch_{BATCH_NUMBER}"

CHECKPOINT_DIR = OUTPUT_DIR / "per_stock_trades"

CHECKPOINT_FILE = (
    OUTPUT_DIR / "stock_processing_checkpoint.csv"
)


# ==========================================================
# ATOMIC CSV SAVE
# ==========================================================

def save_csv_safely(df, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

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

        symbol = str(
            record.get("Symbol", "")
        ).strip()

        if symbol:
            results[symbol] = record

    return results


# ==========================================================
# CHECK WHETHER A STOCK IS REALLY COMPLETE
# ==========================================================

def is_stock_complete(symbol, result):

    if result.get("Status") != "PASS":
        return False

    try:
        trades_generated = int(
            float(result.get("Trades Generated", 0))
        )
    except (TypeError, ValueError):
        return False

    # A successful stock with zero trades needs no trade file.
    if trades_generated == 0:
        return True

    # If trades were generated, the saved file must exist.
    trade_file = (
        CHECKPOINT_DIR / f"{symbol}_trades.csv"
    )

    return trade_file.exists()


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
    print("BREAKOUT RESEARCH BACKTEST V3")
    print("50-STOCK BATCH + CHECKPOINT + RESUME")
    print("======================================")

    print(
        f"Selected batch: {BATCH_NUMBER}/{TOTAL_BATCHES}"
    )

    if not INPUT_DIR.exists():

        raise FileNotFoundError(
            f"Historical data folder not found: {INPUT_DIR}"
        )

    all_files = sorted(
        INPUT_DIR.glob("*_daily_history.csv")
    )

    if not all_files:

        raise FileNotFoundError(
            "No historical daily CSV files found. "
            "Run Historical Data Audit first."
        )

    all_files = all_files[:MAX_STOCKS]

    start_index = (
        BATCH_NUMBER - 1
    ) * BATCH_SIZE

    end_index = min(
        start_index + BATCH_SIZE,
        len(all_files)
    )

    files = all_files[
        start_index:end_index
    ]

    if not files:

        raise RuntimeError(
            f"No historical files found for batch {BATCH_NUMBER}."
        )

    print(
        "Total historical files:",
        len(all_files)
    )

    print(
        "Stocks in this batch:",
        len(files)
    )

    stock_results = load_stock_checkpoint()

    completed_symbols = {
        symbol
        for symbol, result in stock_results.items()
        if is_stock_complete(symbol, result)
    }

    print(
        "Previously completed stocks in this batch:",
        len(completed_symbols)
    )

    remaining = [
        file_path
        for file_path in files
        if file_path.name.replace(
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

            stock_trades_df = pd.DataFrame(
                trades
            )

            # Save trades before marking the stock PASS.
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

        # Save after every stock.
        save_stock_checkpoint(
            stock_results
        )

        print(
            "Checkpoint saved:",
            symbol
        )

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    # ------------------------------------------
    # REBUILD THIS BATCH'S TRADES
    # ------------------------------------------

    print("\nRebuilding batch trade report...")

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

            raise RuntimeError(
                f"Could not read saved trade file "
                f"{trade_path.name}: {error}"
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
            "No breakout trades generated in this batch. "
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

    successful = int(
        (stock_df["Status"] == "PASS").sum()
    )

    failed = int(
        (stock_df["Status"] == "FAIL").sum()
    )

    print("\n======================================")
    print("BREAKOUT RESEARCH BATCH COMPLETED")
    print("======================================")

    print(
        "Batch:",
        f"{BATCH_NUMBER}/{TOTAL_BATCHES}"
    )

    print(
        "Stocks in batch:",
        len(files)
    )

    print(
        "Stocks successful:",
        successful
    )

    print(
        "Stocks failed:",
        failed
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

    print(
        "\nBatch reports saved in:",
        OUTPUT_DIR
    )

    print("====================================")


if __name__ == "__main__":

    main()
