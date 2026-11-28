

import pandas as pd
import numpy as np


# ==========================================
# PATTERN ENGINE - VERSION 1
# VCP, FLAT BASE AND BULL FLAG
# ==========================================

MIN_HISTORY = 70
VOLUME_MULTIPLIER = 1.5



def prepare_pattern_data(daily_df):
    """
    Standardise daily OHLCV data.
    Expects candles in chronological order:
    oldest first, latest last.
    """

    if daily_df is None or daily_df.empty:
        return None

    df = daily_df.copy()

    # Identify original column names
    column_map = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    # Required OHLC columns
    required = ["open", "high", "low", "close"]

    if not all(col in column_map for col in required):
        return None

    # Standardise column names
    rename_map = {
        column_map[col]: col.title()
        for col in required
    }

    # Preserve and standardise date column
    if "date" in column_map:
        rename_map[column_map["date"]] = "Date"

    # Preserve and standardise volume column
    if "volume" in column_map:
        rename_map[column_map["volume"]] = "Volume"

    df = df.rename(columns=rename_map)

    # Add volume if unavailable
    if "Volume" not in df.columns:
        df["Volume"] = 0

    # Convert numeric columns
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Remove invalid OHLC candles
    df = df.dropna(
        subset=["Open", "High", "Low", "Close"]
    ).reset_index(drop=True)

    # Minimum history requirement
    if len(df) < MIN_HISTORY:
        return None

    # Reject invalid closing prices
    if (df["Close"] <= 0).any():
        return None

    # EMA indicators
    df["EMA20"] = df["Close"].ewm(
        span=20,
        adjust=False
    ).mean()

    df["EMA50"] = df["Close"].ewm(
        span=50,
        adjust=False
    ).mean()

    # ATR calculation
    previous_close = df["Close"].shift(1)

    true_range = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - previous_close).abs(),
            (df["Low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    df["ATR14"] = true_range.rolling(14).mean()

    # Daily candle range percentage
    df["Range %"] = (
        (df["High"] - df["Low"])
        / df["Close"]
        * 100
    )

    return df



def get_volume_ratio(df):
    """
    Latest volume compared with the previous
    20 completed sessions' average volume.
    """

    if len(df) < 21:
        return None

    average_volume = df["Volume"].iloc[-21:-1].mean()
    current_volume = df["Volume"].iloc[-1]

    if pd.isna(average_volume) or average_volume <= 0:
        return None

    return round(
        float(current_volume / average_volume),
        2
    )


def make_pattern_result(
    pattern,
    status,
    df,
    pivot,
    structure_low,
    volume_ratio,
    details
):
    latest = df.iloc[-1]

    return {
        "Pattern": pattern,
        "Status": status,
        "Close": round(float(latest["Close"]), 2),
        "Pivot": round(float(pivot), 2),
        "Structure Low": round(float(structure_low), 2),
        "ATR14": (
            round(float(latest["ATR14"]), 2)
            if pd.notna(latest["ATR14"])
            else None
        ),
        "Volume Ratio": volume_ratio,
        "Details": details
    }


def get_breakout_status(close, pivot, volume_ratio):
    """
    A breakout requires a daily close above
    the pivot and volume confirmation.
    """

    if close <= pivot:
        return "WATCH - WAIT FOR BREAKOUT"

    if volume_ratio is None:
        return "BREAKOUT - VOLUME DATA UNAVAILABLE"

    if volume_ratio < VOLUME_MULTIPLIER:
        return "BREAKOUT - VOLUME NOT CONFIRMED"

    return "BREAKOUT CANDIDATE - CONFIRMED"


# ==========================================
# 1. VCP - VOLATILITY CONTRACTION PATTERN
# ==========================================

def detect_vcp(df):
    """
    Looks for progressively contracting price ranges
    while price remains near a resistance pivot.
    """

    if len(df) < 70:
        return None

    latest = df.iloc[-1]

    earlier_range = df["Range %"].iloc[-20:-15].mean()
    middle_range = df["Range %"].iloc[-15:-10].mean()
    recent_range = df["Range %"].iloc[-10:-5].mean()

    if any(pd.isna(x) for x in [
        earlier_range,
        middle_range,
        recent_range
    ]):
        return None

    contraction_1 = middle_range < earlier_range * 0.95
    contraction_2 = recent_range < middle_range * 0.85

    trend_ok = (
        latest["Close"] > latest["EMA20"]
        and latest["EMA20"] > latest["EMA50"]
    )

    pivot = df["High"].iloc[-25:-5].max()

    close_near_pivot = latest["Close"] >= pivot * 0.97

    if not (
        contraction_1
        and contraction_2
        and trend_ok
        and close_near_pivot
    ):
        return None

    volume_ratio = get_volume_ratio(df)

    status = get_breakout_status(
        latest["Close"],
        pivot,
        volume_ratio
    )

    return make_pattern_result(
        "VCP",
        status,
        df,
        pivot,
        df["Low"].iloc[-10:].min(),
        volume_ratio,
        "Contracting price ranges near resistance"
    )


# ==========================================
# 2. FLAT BASE BREAKOUT
# ==========================================

def detect_flat_base(df):
    """
    Looks for a relatively narrow consolidation
    near the upper end of its trading range.
    """

    if len(df) < 70:
        return None

    latest = df.iloc[-1]

    base = df.iloc[-21:-1]

    base_high = base["High"].max()
    base_low = base["Low"].min()

    if base_low <= 0:
        return None

    base_width = (
        (base_high - base_low)
        / base_low
        * 100
    )

    trend_ok = (
        latest["Close"] > latest["EMA20"]
        and latest["EMA20"] > latest["EMA50"]
    )

    near_base_high = (
        latest["Close"] >= base_low + (base_high - base_low) * 0.75
    )

    if not (
        base_width <= 12
        and trend_ok
        and near_base_high
    ):
        return None

    volume_ratio = get_volume_ratio(df)

    status = get_breakout_status(
        latest["Close"],
        base_high,
        volume_ratio
    )

    return make_pattern_result(
        "FLAT BASE",
        status,
        df,
        base_high,
        base_low,
        volume_ratio,
        f"Base width: {base_width:.1f}%"
    )


# ==========================================
# 3. BULL FLAG
# ==========================================

def detect_bull_flag(df):
    """
    Looks for a strong upward impulse followed
    by a relatively controlled consolidation.
    """

    if len(df) < 70:
        return None

    latest = df.iloc[-1]

    impulse_start = df["Close"].iloc[-16]
    impulse_end = df["Close"].iloc[-6]

    if impulse_start <= 0:
        return None

    impulse_gain = (
        (impulse_end - impulse_start)
        / impulse_start
        * 100
    )

    flag = df.iloc[-6:-1]

    flag_high = flag["High"].max()
    flag_low = flag["Low"].min()

    impulse_size = impulse_end - impulse_start

    if impulse_size <= 0:
        return None

    retracement = (
        (impulse_end - flag_low)
        / impulse_size
    )

    flag_width = (
        (flag_high - flag_low)
        / impulse_end
        * 100
    )

    trend_ok = (
        latest["Close"] > latest["EMA20"]
        and latest["EMA20"] > latest["EMA50"]
    )

    valid_flag = (
        impulse_gain >= 8
        and 0 <= retracement <= 0.50
        and flag_width <= 8
        and trend_ok
    )

    if not valid_flag:
        return None

    volume_ratio = get_volume_ratio(df)

    status = get_breakout_status(
        latest["Close"],
        flag_high,
        volume_ratio
    )

    return make_pattern_result(
        "BULL FLAG",
        status,
        df,
        flag_high,
        flag_low,
        volume_ratio,
        f"Impulse gain: {impulse_gain:.1f}%"
    )


# ==========================================
# MAIN FUNCTION
# ==========================================

def detect_chart_patterns(daily_df):
    """
    Detects all supported patterns.

    Returns a list of pattern dictionaries.
    Returns an empty list if no pattern is found.

    IMPORTANT:
    Supply completed daily candles only.
    """

    df = prepare_pattern_data(daily_df)

    if df is None:
        return []

    results = []

    detectors = [
        detect_vcp,
        detect_flat_base,
        detect_bull_flag
    ]

    for detector in detectors:
        try:
            result = detector(df)

            if result is not None:
                results.append(result)

        except (ValueError, TypeError, KeyError, IndexError):
            continue

    return results
