
import pandas as pd
import numpy as np

def calculate_indicators(df):
    df = df.copy()

    # Exponential moving averages
    df["EMA20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["close"].ewm(span=50, adjust=False).mean()

    # RSI 14
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # Stochastic RSI (14,14,3,3)
    rsi_min = df["RSI"].rolling(14).min()
    rsi_max = df["RSI"].rolling(14).max()

    stoch = 100 * (
        (df["RSI"] - rsi_min) /
        (rsi_max - rsi_min).replace(0, np.nan)
    )

    df["Stoch_K"] = stoch.rolling(3).mean()
    df["Stoch_D"] = df["Stoch_K"].rolling(3).mean()

    return df
