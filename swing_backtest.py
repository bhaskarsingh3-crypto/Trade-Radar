4import pandas as pd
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
    
def detect_breakout_signals(df):

    if df is None or df.empty:
        return None

    df = df.copy()

    # Previous 20-day average volume
    df["Previous_Volume_Avg20"] = (
        df["volume"].shift(1).rolling(20).mean()
    )

    # Breakout above previous 20-day resistance
    df["Breakout"] = (
        df["close"] > df["Resistance20"]
    )

    # Volume confirmation
    df["Volume_Confirmed"] = (
        df["volume"] >=
        1.5 * df["Previous_Volume_Avg20"]
    )

    # Avoid excessively extended entries
    df["Not_Extended"] = (
        (df["close"] - df["EMA20"]) <=
        (2 * df["ATR14"])
    )

    # Final breakout candidate
    df["Breakout_Signal"] = (
        df["Breakout"]
        & df["Volume_Confirmed"]
        & df["Not_Extended"]
    )

    return df
    
def simulate_breakout_trade(
    df,
    signal_index,
    target_r=1.5,
    max_holding=10
):

    if signal_index + 1 >= len(df):
        return None

    signal = df.iloc[signal_index]
    next_day = df.iloc[signal_index + 1]

    resistance = signal["Resistance20"]
    atr = signal["ATR14"]

    if pd.isna(resistance) or pd.isna(atr):
        return None

    # Entry on next trading day's open
    entry = float(next_day["open"])

    # Skip invalid gap-up or gap-down entries
    if entry < resistance:
        return None

    if entry > resistance + atr:
        return None

    # Initial stop-loss
    stop = float(signal["low"] - 0.25 * atr)

    risk = entry - stop

    if risk <= 0:
        return None

    target = entry + (risk * target_r)

    last_index = min(
        signal_index + max_holding,
        len(df) - 1
    )

    exit_price = None
    exit_date = None
    exit_reason = None

    for i in range(signal_index + 1, last_index + 1):

        candle = df.iloc[i]

        # Stop-loss gap: exit at opening price
        if candle["open"] <= stop:
            exit_price = float(candle["open"])
            exit_reason = "STOP GAP"
            exit_date = candle["date"]
            break

        # Target gap: exit at target price
        if candle["open"] >= target:
            exit_price = target
            exit_reason = "TARGET"
            exit_date = candle["date"]
            break

        stop_hit = candle["low"] <= stop
        target_hit = candle["high"] >= target

        # Conservative assumption: stop first
        if stop_hit:
            exit_price = stop
            exit_reason = "STOP LOSS"
            exit_date = candle["date"]
            break

        if target_hit:
            exit_price = target
            exit_reason = "TARGET"
            exit_date = candle["date"]
            break

    # Time-based exit
    if exit_price is None:
        candle = df.iloc[last_index]
        exit_price = float(candle["close"])
        exit_date = candle["date"]
        exit_reason = "TIME EXIT"

    pnl_per_share = exit_price - entry

    return {
        "Entry Date": next_day["date"],
        "Entry Price": entry,
        "Stop Loss": stop,
        "Target": target,
        "Exit Date": exit_date,
        "Exit Price": exit_price,
        "Exit Reason": exit_reason,
        "Risk Per Share": risk,
        "P&L Per Share": pnl_per_share,
        "Return R": pnl_per_share / risk,
        "Holding Days": (
            last_index - signal_index
        )
    }
