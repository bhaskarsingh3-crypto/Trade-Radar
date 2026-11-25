import pandas as pd
import numpy as np


def prepare_backtest_data(data):
    """
    Prepare historical daily stock data
    for Swing Trade backtesting.
    """

    if data is None or len(data) == 0:
        return None

    df = pd.DataFrame(data).copy()

    required_columns = [
        "date", "open", "high", "low", "close", "volume"
    ]

    if not all(col in df.columns for col in required_columns):
        return None

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    # Daily moving averages
    df["EMA20"] = df["close"].ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = df["close"].ewm(
        span=50, adjust=False
    ).mean()

    # Average volume
    df["Volume_Avg20"] = df["volume"].rolling(20).mean()

    # True Range and ATR
    previous_close = df["close"].shift(1)

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - previous_close).abs()
    tr3 = (df["low"] - previous_close).abs()

    df["TR"] = pd.concat(
        [tr1, tr2, tr3], axis=1
    ).max(axis=1)

    df["ATR14"] = df["TR"].rolling(14).mean()

    # Previous 20-day resistance, excluding current day
    df["Resistance20"] = (
        df["high"].shift(1).rolling(20).max()
    )

    return df
