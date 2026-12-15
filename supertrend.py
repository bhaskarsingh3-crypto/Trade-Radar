import numpy as np
import pandas as pd


def calculate_supertrend(df, period=10, multiplier=2):
    """Calculate Supertrend using Wilder ATR and sequential band updates."""
    required = ["high", "low", "close"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing Supertrend columns: {', '.join(missing)}")

    # Use a clean positional index so upstream DataFrame labels cannot affect
    # band initialization or the final candle lookup.
    work = df.copy().reset_index(drop=True)
    for col in required:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    if work[required].isna().any().any():
        raise ValueError("Missing/non-numeric OHLC values in Supertrend input")
    if len(work) < period + 2:
        raise ValueError("Insufficient candles for Supertrend")

    high = work["high"]
    low = work["low"]
    close = work["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    hl2 = (high + low) / 2
    basic_upper = (hl2 + multiplier * atr).to_numpy(dtype=float)
    basic_lower = (hl2 - multiplier * atr).to_numpy(dtype=float)
    close_values = close.to_numpy(dtype=float)
    atr_values = atr.to_numpy(dtype=float)

    valid = np.flatnonzero(np.isfinite(atr_values))
    if len(valid) == 0:
        raise ValueError("Unable to calculate ATR for Supertrend")

    start = int(valid[0])
    final_upper = np.full(len(work), np.nan, dtype=float)
    final_lower = np.full(len(work), np.nan, dtype=float)
    trend = np.zeros(len(work), dtype=bool)
    st_line = np.full(len(work), np.nan, dtype=float)

    final_upper[start] = basic_upper[start]
    final_lower[start] = basic_lower[start]
    trend[start] = True
    st_line[start] = final_lower[start]

    for i in range(start + 1, len(work)):
        prev_upper = final_upper[i - 1]
        prev_lower = final_lower[i - 1]

        if (
            basic_upper[i] < prev_upper
            or close_values[i - 1] > prev_upper
        ):
            final_upper[i] = basic_upper[i]
        else:
            final_upper[i] = prev_upper

        if (
            basic_lower[i] > prev_lower
            or close_values[i - 1] < prev_lower
        ):
            final_lower[i] = basic_lower[i]
        else:
            final_lower[i] = prev_lower

        if trend[i - 1]:
            trend[i] = not (close_values[i] < final_lower[i])
        else:
            trend[i] = close_values[i] > final_upper[i]

        st_line[i] = final_lower[i] if trend[i] else final_upper[i]

    work["ATR"] = atr
    work["Supertrend"] = st_line
    work["ST_Bullish"] = trend

    if not np.isfinite(work["Supertrend"].iloc[-1]):
        raise ValueError("Latest Supertrend value is not finite")

    return work
