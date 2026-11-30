
import pandas as pd
import numpy as np


# ==========================================
# FLAT BASE QUALITY ENGINE
# PHASE 1 - QUALITY MEASUREMENTS
# Independent research module
# ==========================================

MIN_DAILY_HISTORY = 350
MIN_WEEKLY_HISTORY = 65

# Test several base durations independently.
BASE_LENGTHS_WEEKS = [
    20, 30, 40, 50, 60, 80, 100
]


# ==========================================
# 1. PREPARE DAILY DATA
# ==========================================

def prepare_quality_daily_data(daily_df):

    if daily_df is None or daily_df.empty:
        return None

    df = daily_df.copy()

    column_map = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    required = [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]

    if not all(col in column_map for col in required):
        return None

    rename_map = {
        column_map[col]: col.title()
        for col in required
    }

    df = df.rename(columns=rename_map)

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    if df["Date"].dt.tz is not None:
        df["Date"] = (
            df["Date"]
            .dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
        )

    for col in [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]
    )

    df = df.sort_values("Date")

    df = df.drop_duplicates(
        subset=["Date"],
        keep="last"
    ).reset_index(drop=True)

    df = df[
        (df["Open"] > 0)
        & (df["High"] > 0)
        & (df["Low"] > 0)
        & (df["Close"] > 0)
        & (df["Volume"] >= 0)
    ].reset_index(drop=True)

    # Do not exclude today's date here.
    # Historical backtesting passes one historical
    # signal date at a time.

    if len(df) < MIN_DAILY_HISTORY:
        return None

    df["EMA20"] = df["Close"].ewm(
        span=20,
        adjust=False
    ).mean()

    df["EMA50"] = df["Close"].ewm(
        span=50,
        adjust=False
    ).mean()

    previous_close = df["Close"].shift(1)

    true_range = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - previous_close).abs(),
            (df["Low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    df["ATR14"] = true_range.rolling(
        14
    ).mean()

    return df


# ==========================================
# 2. PREPARE WEEKLY DATA
# ==========================================

def prepare_quality_weekly_data(daily_df):

    if daily_df is None or daily_df.empty:
        return None

    df = daily_df.copy()

    df = df.set_index("Date")

    weekly = df.resample("W-FRI").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum"
    }).dropna()

    weekly = weekly.reset_index()

    if len(weekly) < MIN_WEEKLY_HISTORY:
        return None

    weekly["EMA20"] = weekly["Close"].ewm(
        span=20,
        adjust=False
    ).mean()

    weekly["EMA50"] = weekly["Close"].ewm(
        span=50,
        adjust=False
    ).mean()

    return weekly


# ==========================================
# 3. DAILY BREAKOUT VOLUME
# ==========================================

def calculate_daily_volume_ratio(daily_df):

    if daily_df is None or len(daily_df) < 21:
        return None

    average_volume = (
        daily_df["Volume"].iloc[-21:-1].mean()
    )

    current_volume = (
        daily_df["Volume"].iloc[-1]
    )

    if (
        pd.isna(average_volume)
        or average_volume <= 0
    ):
        return None

    return round(
        float(current_volume / average_volume),
        3
    )


# ==========================================
# 4. BASE DURATION CATEGORY
# ==========================================

def get_duration_category(length):

    if 20 <= length < 40:
        return "20-40 WEEKS"

    if 40 <= length < 60:
        return "40-60 WEEKS"

    if 60 <= length <= 100:
        return "60-100 WEEKS"

    return "OTHER"


# ==========================================
# 5. BASE QUALITY MEASUREMENTS
# ==========================================

def calculate_base_quality_metrics(base):

    length = len(base)

    if length < 4:
        return None

    base_high = float(
        base["High"].max()
    )

    base_low = float(
        base["Low"].min()
    )

    if base_low <= 0 or base_high <= base_low:
        return None

    base_width_pct = (
        (base_high - base_low)
        / base_low
        * 100
    )

    # --------------------------------------
    # Weekly volume contraction
    # --------------------------------------

    midpoint = length // 2

    first_half = base.iloc[:midpoint]
    second_half = base.iloc[midpoint:]

    first_half_volume = float(
        first_half["Volume"].mean()
    )

    second_half_volume = float(
        second_half["Volume"].mean()
    )

    if first_half_volume > 0:

        volume_contraction_ratio = (
            second_half_volume
            / first_half_volume
        )

        volume_contraction_pct = (
            1 - volume_contraction_ratio
        ) * 100

    else:

        volume_contraction_ratio = None
        volume_contraction_pct = None

    # --------------------------------------
    # Progressive price tightening
    # --------------------------------------

    first_half_range_pct = (
        (
            first_half["High"]
            - first_half["Low"]
        )
        / first_half["Close"]
        * 100
    ).mean()

    second_half_range_pct = (
        (
            second_half["High"]
            - second_half["Low"]
        )
        / second_half["Close"]
        * 100
    ).mean()

    if (
        pd.notna(first_half_range_pct)
        and first_half_range_pct > 0
        and pd.notna(second_half_range_pct)
    ):

        tightening_ratio = (
            second_half_range_pct
            / first_half_range_pct
        )

        tightening_pct = (
            1 - tightening_ratio
        ) * 100

    else:

        tightening_ratio = None
        tightening_pct = None

    return {
        "Base High": round(base_high, 2),

        "Base Low": round(base_low, 2),

        "Base Width %": round(
            base_width_pct, 2
        ),

        "First Half Volume": round(
            first_half_volume, 2
        ),

        "Second Half Volume": round(
            second_half_volume, 2
        ),

        "Volume Contraction Ratio": (
            round(volume_contraction_ratio, 3)
            if volume_contraction_ratio is not None
            else None
        ),

        "Volume Contraction %": (
            round(volume_contraction_pct, 2)
            if volume_contraction_pct is not None
            else None
        ),

        "First Half Range %": round(
            float(first_half_range_pct), 3
        ),

        "Second Half Range %": round(
            float(second_half_range_pct), 3
        ),

        "Progressive Tightening Ratio": (
            round(tightening_ratio, 3)
            if tightening_ratio is not None
            else None
        ),

        "Progressive Tightening %": (
            round(tightening_pct, 2)
            if tightening_pct is not None
            else None
        )
    }


# ==========================================
# 6. DETECT ALL QUALIFYING BASE DURATIONS
# ==========================================

def detect_flat_base_quality(daily_df):
    """
    Measure all qualifying historical weekly bases.

    Common conditions:
    - Weekly trend confirmed
    - Base position at least 70%
    - Base ends before the signal week

    No maximum base-width filter.
    No minimum volume-contraction filter.
    No minimum breakout-volume filter.

    Returns one row per qualifying base duration.
    """

    daily = prepare_quality_daily_data(
        daily_df
    )

    if daily is None:
        return pd.DataFrame()

    weekly = prepare_quality_weekly_data(
        daily
    )

    if weekly is None:
        return pd.DataFrame()

    latest_daily = daily.iloc[-1]

    signal_date = latest_daily["Date"]

    signal_week_end = (
        signal_date
        + pd.Timedelta(
            days=(4 - signal_date.weekday()) % 7
        )
    )

    # Exclude the signal week from weekly
    # trend calculations and historical base.
    weekly_before_signal = weekly[
        weekly["Date"] < signal_week_end
    ].copy()

    if len(weekly_before_signal) < MIN_WEEKLY_HISTORY:
        return pd.DataFrame()

    latest_weekly = weekly_before_signal.iloc[-1]

    # --------------------------------------
    # Common weekly trend filter
    # --------------------------------------

    weekly_trend_ok = (
        latest_weekly["Close"] > latest_weekly["EMA20"]
        and latest_weekly["EMA20"] > latest_weekly["EMA50"]
    )

    if not weekly_trend_ok:
        return pd.DataFrame()

    daily_close = float(
        latest_daily["Close"]
    )

    volume_ratio = calculate_daily_volume_ratio(
        daily
    )

    results = []

    # --------------------------------------
    # Evaluate every base duration separately
    # --------------------------------------

    for length in BASE_LENGTHS_WEEKS:

        if len(weekly_before_signal) < length:
            continue

        base = weekly_before_signal.iloc[-length:]

        metrics = calculate_base_quality_metrics(
            base
        )

        if metrics is None:
            continue

        base_high = metrics["Base High"]
        base_low = metrics["Base Low"]

        # Position within the base
        base_position = (
            (float(latest_weekly["Close"]) - base_low)
            / (base_high - base_low)
            * 100
        )

        # Retain the existing 70% position condition.
        if base_position < 70:
            continue

        # Breakout status is recorded, not used
        # as a quality filter.
        breakout = daily_close > base_high

        if breakout and volume_ratio is not None:
            if volume_ratio >= 1.5:
                breakout_status = "BREAKOUT CONFIRMED"
            else:
                breakout_status = "BREAKOUT - LOW VOLUME"

        elif breakout:
            breakout_status = "BREAKOUT - VOLUME UNAVAILABLE"

        else:
            breakout_status = "BASE FORMING"

        result = {
            "Signal Date": signal_date,

            "Pattern": "FLAT BASE",

            "Base Duration Weeks": length,

            "Base Duration Category": (
                get_duration_category(length)
            ),

            "Weekly Trend Confirmed": True,

            "Weekly Close": round(
                float(latest_weekly["Close"]), 2
            ),

            "Base Position %": round(
                float(base_position), 2
            ),

            "Daily Close": round(
                daily_close, 2
            ),

            "Daily Volume Ratio": volume_ratio,

            "Breakout": breakout,

            "Breakout Status": breakout_status,

            "Daily EMA20": round(
                float(latest_daily["EMA20"]), 2
            ),

            "Daily ATR14": (
                round(float(latest_daily["ATR14"]), 2)
                if pd.notna(latest_daily["ATR14"])
                else None
            )
        }

        result.update(metrics)

        results.append(result)

    if not results:
        return pd.DataFrame()

    return pd.DataFrame(results)

