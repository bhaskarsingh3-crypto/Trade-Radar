
import pandas as pd


def calculate_supertrend(df, period=10, multiplier=2):
    df = df.copy()

    if len(df) < period + 2:
        raise ValueError("Insufficient candles for Supertrend")

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    # True Range
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)

    # Wilder ATR
    atr = tr.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period
    ).mean()

    hl2 = (high + low) / 2

    upper = hl2 + multiplier * atr
    lower = hl2 - multiplier * atr

    final_upper = upper.copy()
    final_lower = lower.copy()

    # Seed the first valid ATR bands directly. Starting from the preceding
    # NaN row would propagate NaNs through the entire Supertrend series.
    first_valid = atr.first_valid_index()
    if first_valid is None:
        raise ValueError("Unable to calculate ATR for Supertrend")

    start = df.index.get_loc(first_valid)
    for i in range(start + 1, len(df)):
        if (
            upper.iloc[i] < final_upper.iloc[i - 1]
            or close.iloc[i - 1] > final_upper.iloc[i - 1]
        ):
            final_upper.iloc[i] = upper.iloc[i]
        else:
            final_upper.iloc[i] = final_upper.iloc[i - 1]

        if (
            lower.iloc[i] > final_lower.iloc[i - 1]
            or close.iloc[i - 1] < final_lower.iloc[i - 1]
        ):
            final_lower.iloc[i] = lower.iloc[i]
        else:
            final_lower.iloc[i] = final_lower.iloc[i - 1]

    trend = pd.Series(index=df.index, dtype="bool")
    st_line = pd.Series(index=df.index, dtype="float64")

    # Initialise trend after ATR becomes available
    first_valid = atr.first_valid_index()
    start = df.index.get_loc(first_valid)

    trend.iloc[:start] = False
    st_line.iloc[:start] = float("nan")

    trend.iloc[start] = True
    st_line.iloc[start] = final_lower.iloc[start]

    for i in range(start + 1, len(df)):
        if trend.iloc[i - 1]:
            trend.iloc[i] = not (
                close.iloc[i] < final_lower.iloc[i]
            )
        else:
            trend.iloc[i] = (
                close.iloc[i] > final_upper.iloc[i]
            )

        st_line.iloc[i] = (
            final_lower.iloc[i]
            if trend.iloc[i]
            else final_upper.iloc[i]
        )

    df["ATR"] = atr
    df["Supertrend"] = st_line
    df["ST_Bullish"] = trend

    return df
