
import time
from datetime import date, timedelta
from pathlib import Path
from io import StringIO

import pandas as pd
import requests

from zerodha_data import connect_zerodha
from instruments import get_instrument_token


# ==================================================
# HISTORICAL DATA AUDIT V2
# Full NIFTY 200 universe
# Zerodha historical daily data
# ==================================================

HISTORY_YEARS = 10

CHUNK_DAYS = 1800

REQUEST_DELAY_SECONDS = 0.5

LARGE_PRICE_MOVE_PCT = 25.0

MIN_HISTORY_YEARS = 10.0

NIFTY_200_CSV_URL = (
    "https://www.niftyindices.com/"
    "IndexConstituent/ind_nifty200list.csv"
)

OUTPUT_DIR = Path("historical_data_audit_results")


# ==================================================
# LOAD NIFTY 200 CONSTITUENTS
# ==================================================

def load_nifty_200_symbols():

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://www.niftyindices.com/"
    }

    response = requests.get(
        NIFTY_200_CSV_URL,
        headers=headers,
        timeout=45
    )

    response.raise_for_status()

    frame = pd.read_csv(
        StringIO(response.text)
    )

    columns = {
        str(column).strip().lower(): column
        for column in frame.columns
    }

    if "symbol" not in columns:

        raise RuntimeError(
            "Nifty 200 CSV does not contain "
            "a Symbol column."
        )

    symbols = (
        frame[columns["symbol"]]
        .dropna()
        .astype(str)
        .str.strip()
        .str.upper()
        .drop_duplicates()
        .tolist()
    )

    if len(symbols) != 200:

        raise RuntimeError(
            f"Expected 200 Nifty 200 stocks. "
            f"Received {len(symbols)}. "
            "Stopping audit to prevent "
            "an incomplete universe scan."
        )

    return symbols


# ==================================================
# DOWNLOAD HISTORICAL DATA
# ==================================================

def download_history(kite, token, symbol):

    end_date = date.today()

    start_date = end_date - timedelta(
        days=HISTORY_YEARS * 365 + 5
    )

    all_candles = []

    failures = []

    chunk_end = end_date

    while chunk_end > start_date:

        chunk_start = max(
            start_date,
            chunk_end - timedelta(days=CHUNK_DAYS)
        )

        try:

            candles = kite.historical_data(
                token,
                chunk_start,
                chunk_end,
                "day"
            )

            all_candles.extend(candles)

            print(
                f"{symbol}: "
                f"{chunk_start} to {chunk_end} "
                f"- {len(candles)} candles"
            )

        except Exception as error:

            failures.append({
                "Symbol": symbol,
                "Start": str(chunk_start),
                "End": str(chunk_end),
                "Error": str(error)
            })

            print(
                f"DOWNLOAD ERROR {symbol}: {error}"
            )

        chunk_end = (
            chunk_start - timedelta(days=1)
        )

        time.sleep(REQUEST_DELAY_SECONDS)

    if not all_candles:

        return pd.DataFrame(), failures

    df = pd.DataFrame(all_candles)

    required_columns = [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing historical columns: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        utc=True,
        errors="coerce"
    )

    df["date"] = (
        df["date"]
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )

    df = df.rename(columns={
        "date": "Date",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume"
    })

    df = (
        df.sort_values("Date")
        .reset_index(drop=True)
    )

    return df, failures


# ==================================================
# AUDIT INDIVIDUAL STOCK
# ==================================================

def audit_stock(symbol, df, download_failures):

    if df.empty:

        return {
            "Symbol": symbol,
            "Status": "FAIL",
            "Candles": 0,
            "Download Failures": download_failures,
            "Error": "No historical data received"
        }

    duplicate_count = int(
        df["Date"].duplicated().sum()
    )

    clean = (
        df.drop_duplicates(
            "Date",
            keep="last"
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )

    numeric_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    for column in numeric_columns:

        clean[column] = pd.to_numeric(
            clean[column],
            errors="coerce"
        )

    prices = clean[
        ["Open", "High", "Low", "Close"]
    ]

    invalid_rows = (
        prices.isna().any(axis=1)
        | clean["Volume"].isna()
        | (prices <= 0).any(axis=1)
        | (clean["Volume"] < 0)
        | (
            clean["High"]
            < clean[
                ["Open", "Close", "Low"]
            ].max(axis=1)
        )
        | (
            clean["Low"]
            > clean[
                ["Open", "Close", "High"]
            ].min(axis=1)
        )
    )

    invalid_count = int(
        invalid_rows.sum()
    )

    clean["Daily Change %"] = (
        clean["Close"].pct_change() * 100
    )

    large_moves = clean[
        clean["Daily Change %"].abs()
        >= LARGE_PRICE_MOVE_PCT
    ].copy()

    clean["Gap Between Candles Days"] = (
        clean["Date"].diff().dt.days
    )

    long_gaps = clean[
        clean["Gap Between Candles Days"] > 7
    ].copy()

    first_date = clean["Date"].min()

    last_date = clean["Date"].max()

    years_covered = (
        (last_date - first_date).days / 365.25
    )

    years_covered = round(
        years_covered,
        2
    )

    # ----------------------------------------------
    # STATUS CLASSIFICATION
    # ----------------------------------------------

    if (
        invalid_count > 0
        or duplicate_count > 0
        or download_failures > 0
    ):

        status = "FAIL"

    elif (
        years_covered < MIN_HISTORY_YEARS
        or len(large_moves) > 0
        or len(long_gaps) > 0
    ):

        status = "WARNING"

    else:

        status = "PASS"

    # ----------------------------------------------
    # SAVE INDIVIDUAL REPORTS
    # ----------------------------------------------

    clean.to_csv(
        OUTPUT_DIR / f"{symbol}_daily_history.csv",
        index=False
    )

    large_moves.to_csv(
        OUTPUT_DIR / f"{symbol}_large_price_moves.csv",
        index=False
    )

    long_gaps.to_csv(
        OUTPUT_DIR / f"{symbol}_long_gaps.csv",
        index=False
    )

    # ----------------------------------------------
    # SUMMARY
    # ----------------------------------------------

    summary = {
        "Symbol": symbol,
        "Status": status,
        "Candles": len(clean),
        "First Date": first_date.date(),
        "Last Date": last_date.date(),
        "Calendar Years Covered": years_covered,
        "Duplicate Dates": duplicate_count,
        "Invalid OHLCV Rows": invalid_count,
        "Large Price Moves >=25%": len(large_moves),
        "Gaps >7 Calendar Days": len(long_gaps),
        "Download Failures": download_failures
    }

    return summary


# ==================================================
# MAIN AUDIT
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n====================================")
    print("HISTORICAL DATA AUDIT V2")
    print("====================================")

    print("Loading Nifty 200 constituents...")

    symbols = load_nifty_200_symbols()

    print(
        f"Universe loaded successfully: "
        f"{len(symbols)} stocks"
    )

    pd.DataFrame({
        "Symbol": symbols
    }).to_csv(
        OUTPUT_DIR / "nifty_200_universe.csv",
        index=False
    )

    print(
        "History target:",
        HISTORY_YEARS,
        "years"
    )

    # ----------------------------------------------
    # ZERODHA CONNECTION
    # ----------------------------------------------

    kite, profile = connect_zerodha()

    if kite is None:

        raise RuntimeError(
            "Zerodha connection failed. "
            "Check configured credentials."
        )

    print("Zerodha connection successful.")

    summaries = []

    download_failures = []

    # ----------------------------------------------
    # SCAN ALL 200 STOCKS
    # ----------------------------------------------

    for index, symbol in enumerate(
        symbols,
        start=1
    ):

        print("\n====================================")

        print(
            f"[{index}/{len(symbols)}] "
            f"Auditing {symbol}"
        )

        try:

            token = get_instrument_token(
                kite,
                symbol
            )

            if token is None:

                raise ValueError(
                    "NSE instrument token not found"
                )

            df, failures = download_history(
                kite,
                token,
                symbol
            )

            for failure in failures:

                download_failures.append(
                    failure
                )

            summary = audit_stock(
                symbol,
                df,
                len(failures)
            )

            summaries.append(summary)

            print(
                "\nRESULT:",
                summary
            )

        except Exception as error:

            print(
                f"FAILED {symbol}: {error}"
            )

            summaries.append({
                "Symbol": symbol,
                "Status": "FAIL",
                "Error": str(error)
            })

        time.sleep(
            REQUEST_DELAY_SECONDS
        )

    # ----------------------------------------------
    # SAVE SUMMARY REPORTS
    # ----------------------------------------------

    summary_df = pd.DataFrame(
        summaries
    )

    summary_df.to_csv(
        OUTPUT_DIR
        / "historical_data_audit_summary.csv",
        index=False
    )

    pd.DataFrame(
        download_failures
    ).to_csv(
        OUTPUT_DIR
        / "historical_data_download_failures.csv",
        index=False
    )

    # ----------------------------------------------
    # FINAL AUDIT SUMMARY
    # ----------------------------------------------

    pass_count = int(
        (summary_df["Status"] == "PASS").sum()
    )

    warning_count = int(
        (summary_df["Status"] == "WARNING").sum()
    )

    fail_count = int(
        (summary_df["Status"] == "FAIL").sum()
    )

    print("\n====================================")
    print("HISTORICAL DATA AUDIT COMPLETED")
    print("====================================")

    print("Total stocks:", len(symbols))

    print("Stocks audited:", len(summary_df))

    print("PASS:", pass_count)

    print("WARNING:", warning_count)

    print("FAIL:", fail_count)

    print("\nINDIVIDUAL STOCK RESULTS")

    print(
        summary_df.to_string(index=False)
    )

    print("\nReports saved in:", OUTPUT_DIR)

    print("====================================")

    if len(summary_df) != len(symbols):

        raise RuntimeError(
            "Audit did not produce one result "
            "for every Nifty 200 stock."
        )


if __name__ == "__main__":

    main()
