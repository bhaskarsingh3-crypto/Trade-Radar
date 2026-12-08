

import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from zerodha_data import connect_zerodha
from instruments import get_instrument_token


# ==========================================
# HISTORICAL DATA AUDIT
# Independent research utility
# Pilot: 5 NSE stocks
# ==========================================

SYMBOLS = [
    "RELIANCE",
    "TCS",
    "HDFCBANK",
    "INFY",
    "ICICIBANK",
]

HISTORY_YEARS = 10

# Smaller date chunks to avoid oversized requests.
CHUNK_DAYS = 1800

REQUEST_DELAY_SECONDS = 0.5

# Flag for investigation, not automatic rejection.
LARGE_PRICE_MOVE_PCT = 25.0

OUTPUT_DIR = Path("historical_data_audit_results")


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
                f"{symbol}: {chunk_start} to "
                f"{chunk_end} - {len(candles)} candles"
            )

        except Exception as error:

            failures.append({
                "Start": str(chunk_start),
                "End": str(chunk_end),
                "Error": str(error)
            })

            print(
                f"DOWNLOAD ERROR {symbol}: {error}"
            )

        chunk_end = chunk_start - timedelta(days=1)

        time.sleep(REQUEST_DELAY_SECONDS)

    if not all_candles:
        return pd.DataFrame(), failures

    df = pd.DataFrame(all_candles)

    df["date"] = pd.to_datetime(
        df["date"], utc=True, errors="coerce"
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
        "volume": "Volume",
    })

    df = df.sort_values("Date").reset_index(drop=True)

    return df, failures


def audit_stock(symbol, df):

    if df.empty:
        return {
            "Symbol": symbol,
            "Status": "NO DATA",
            "Candles": 0,
        }, pd.DataFrame()

    duplicate_count = int(
        df["Date"].duplicated().sum()
    )

    clean = (
        df.drop_duplicates("Date", keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )

    numeric_columns = [
        "Open", "High", "Low", "Close", "Volume"
    ]

    for column in numeric_columns:
        clean[column] = pd.to_numeric(
            clean[column], errors="coerce"
        )

    invalid_rows = (
        clean[numeric_columns].isna().any(axis=1)
        | (clean[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
        | (clean["Volume"] < 0)
        | (clean["High"] < clean[["Open", "Close", "Low"]].max(axis=1))
        | (clean["Low"] > clean[["Open", "Close", "High"]].min(axis=1))
    )

    invalid_count = int(invalid_rows.sum())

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

    summary = {
        "Symbol": symbol,
        "Status": "REVIEW REQUIRED" if (
            invalid_count > 0 or duplicate_count > 0
        ) else "BASIC CHECK PASSED",
        "Candles": len(clean),
        "First Date": clean["Date"].min().date(),
        "Last Date": clean["Date"].max().date(),
        "Calendar Years Covered": round(
            (clean["Date"].max() - clean["Date"].min()).days / 365.25,
            2
        ),
        "Duplicate Dates": duplicate_count,
        "Invalid OHLCV Rows": invalid_count,
        "Large Price Moves >=25%": len(large_moves),
        "Gaps >7 Calendar Days": len(long_gaps),
    }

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

    return summary, clean


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n====================================")
    print("HISTORICAL DATA AUDIT")
    print("====================================")

    print("Stocks:", SYMBOLS)
    print("History target:", HISTORY_YEARS, "years")

    kite, profile = connect_zerodha()

    if kite is None:
        raise RuntimeError(
            "Zerodha connection failed. "
            "Check configured credentials."
        )

    print("Zerodha connection successful.")

    summaries = []
    download_failures = []

    for index, symbol in enumerate(SYMBOLS, start=1):

        print(
            f"\n[{index}/{len(SYMBOLS)}] "
            f"Auditing {symbol}"
        )

        try:

            token = get_instrument_token(
                kite, symbol
            )

            if token is None:
                raise ValueError(
                    "NSE instrument token not found"
                )

            df, chunk_failures = download_history(
                kite, token, symbol
            )

            for failure in chunk_failures:
                failure["Symbol"] = symbol
                download_failures.append(failure)

            summary, clean = audit_stock(
                symbol, df
            )

            summaries.append(summary)

            print("\nRESULT:", summary)

        except Exception as error:

            print(
                f"FAILED {symbol}: {error}"
            )

            summaries.append({
                "Symbol": symbol,
                "Status": "FAILED",
                "Error": str(error),
            })

        time.sleep(REQUEST_DELAY_SECONDS)

    pd.DataFrame(summaries).to_csv(
        OUTPUT_DIR / "historical_data_audit_summary.csv",
        index=False
    )

    pd.DataFrame(download_failures).to_csv(
        OUTPUT_DIR / "historical_data_download_failures.csv",
        index=False
    )

    print("\n====================================")
    print("AUDIT COMPLETED")
    print("====================================")

    print(
        pd.DataFrame(summaries).to_string(index=False)
    )

    print("\nReports saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
