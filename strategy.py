
import pandas as pd
import numpy as np


def calculate_indicators(df):
    df = df.copy()

    required = ["open", "high", "low", "close", "volume"]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["EMA20"] = df["close"].ewm(
        span=20, adjust=False, min_periods=20
    ).mean()

    df["EMA50"] = df["close"].ewm(
        span=50, adjust=False, min_periods=50
    ).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    df.loc[(avg_loss == 0) & (avg_gain > 0), "RSI"] = 100
    df.loc[(avg_gain == 0) & (avg_loss > 0), "RSI"] = 0
    df.loc[(avg_gain == 0) & (avg_loss == 0), "RSI"] = 50

    rsi_min = df["RSI"].rolling(14).min()
    rsi_max = df["RSI"].rolling(14).max()
    rsi_range = (rsi_max - rsi_min).replace(0, np.nan)

    stoch = 100 * ((df["RSI"] - rsi_min) / rsi_range)

    df["Stoch_K"] = stoch.rolling(3).mean()
    df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()

    df["Volume_Avg20"] = df["volume"].rolling(20).mean()

    return df


def convert_daily_to_weekly(df):

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).date()

    df = df[df["date"].dt.date < today]

    df = df.set_index("date")

    weekly = df.resample("W-FRI").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    })

    weekly = weekly.dropna().reset_index()

    current_friday = today + pd.Timedelta(
        days=4 - today.weekday()
    )

    # Compare dates rather than timezone-aware timestamps
    weekly = weekly[
        weekly["date"].dt.date < current_friday
    ]

    return weekly
    


def convert_daily_to_monthly(df):

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).date()

    df = df[df["date"].dt.date < today]

    df = df.set_index("date")

    monthly = df.resample("ME").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    })

    monthly = monthly.dropna().reset_index()

    current_month = pd.Timestamp(
        today.year, today.month, 1
    ).date()

    monthly = monthly[
        monthly["date"].dt.date < current_month
    ]

    return monthly

