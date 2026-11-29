
import pandas as pd
import numpy as np


# ==========================================
# FLAT BASE ENGINE - VERSION 1
# WEEKLY BASE + DAILY CONFIRMATION
# ==========================================

MIN_DAILY_HISTORY = 100
MIN_WEEKLY_HISTORY = 65

BASE_LENGTHS_WEEKS = [20, 30, 40, 60]

MAX_BASE_WIDTH_PCT = 15.0
MIN_VOLUME_RATIO = 1.5


# ==========================================
# 1. PREPARE DAILY DATA
# ==========================================

def prepare_daily_data(daily_df):

    if daily_df is None or daily_df.empty:
        return None

    df = daily_df.copy()

    column_map = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    required = ["open", "high", "low", "close"]

    if not all(col in column_map for col in required):
        return None

    rename_map = {
        column_map[col]: col.title()
        for col in required
    }

    if "date" in column_map:
        rename_map[column_map["date"]] = "Date"

    if "volume" in column_map:
        rename_map[column_map["volume"]] = "Volume"

    df = df.rename(columns=rename_map)

    if "Date" not in df.columns:
        return None

    if "Volume" not in df.columns:
        df["Volume"] = 0

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    # Convert timezone-aware dates to IST
    if df["Date"].dt.tz is not None:
        df["Date"] = (
            df["Date"]
            .dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
        )

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=["Date", "Open", "High", "Low", "Close"]
    )

    df = df.sort_values("Date")

    df = df.drop_duplicates(
        subset=["Date"],
        keep="last"
    ).reset_index(drop=True)

    # Exclude today's incomplete daily candle
    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).tz_localize(None).normalize()

    df = df[
        df["Date"].dt.normalize() < today
    ].reset_index(drop=True)

    if len(df) < MIN_DAILY_HISTORY:
        return None

    if (df["Close"] <= 0).any():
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

    df["ATR14"] = true_range.rolling(14).mean()

    return df


# ==========================================
# 2. PREPARE COMPLETED WEEKLY DATA
# ==========================================

def prepare_weekly_data(daily_df):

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

    # Exclude incomplete current week
    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).tz_localize(None).normalize()

    current_week_end = today + pd.Timedelta(
        days=(4 - today.weekday()) % 7
    )

    if (
        len(weekly) > 0
        and weekly.index[-1].normalize() >= current_week_end
    ):
        weekly = weekly.iloc[:-1]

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

    return weekly.reset_index()


# ==========================================
# 3. DAILY VOLUME CONFIRMATION
# ==========================================

def get_daily_volume_ratio(df):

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


# ==========================================
# 4. FLAT BASE DETECTION
# ==========================================

def detect_flat_base(daily_df):
    """
    Weekly base detection with daily breakout confirmation.

    Only completed daily and weekly candles are used.
    """

    daily = prepare_daily_data(daily_df)

    if daily is None:
        return None

    weekly = prepare_weekly_data(daily)

    if weekly is None:
        return None

    latest_daily = daily.iloc[-1]
    latest_weekly = weekly.iloc[-1]

    # Weekly trend confirmation
    weekly_trend_ok = (
        latest_weekly["Close"] > latest_weekly["EMA20"]
        and latest_weekly["EMA20"] > latest_weekly["EMA50"]
    )

    if not weekly_trend_ok:
        return None

    best_setup = None

    for length in BASE_LENGTHS_WEEKS:

        if len(weekly) < length + 1:
            continue

        # Exclude the latest completed week.
        # This prevents the breakout week from
        # contaminating the historical base.
        base = weekly.iloc[-(length + 1):-1]

        base_high = float(base["High"].max())
        base_low = float(base["Low"].min())

        if base_low <= 0:
            continue

        base_width = (
            (base_high - base_low)
            / base_low
            * 100
        )

        if base_width > MAX_BASE_WIDTH_PCT:
            continue

        if base_high <= base_low:
            continue

        # Price position within the base
        base_position = (
            (latest_weekly["Close"] - base_low)
            / (base_high - base_low)
        )

        if base_position < 0.70:
            continue

        # Weekly volume contraction
        first_half_volume = (
            base["Volume"].iloc[:length // 2].mean()
        )

        second_half_volume = (
            base["Volume"].iloc[length // 2:].mean()
        )

        if (
            pd.notna(first_half_volume)
            and first_half_volume > 0
            and second_half_volume > first_half_volume * 1.10
        ):
            continue

        # Daily breakout confirmation
        volume_ratio = get_daily_volume_ratio(daily)

        daily_close = float(latest_daily["Close"])

        if daily_close > base_high:

            if volume_ratio is None:
                status = "BREAKOUT - VOLUME DATA UNAVAILABLE"

            elif volume_ratio >= MIN_VOLUME_RATIO:
                status = "BREAKOUT CONFIRMED"

            else:
                status = "BREAKOUT - VOLUME NOT CONFIRMED"

        else:
            status = "BASE FORMING - WAIT FOR BREAKOUT"

        result = {
            "Pattern": "FLAT BASE",
            "Status": status,
            "Base Duration Weeks": length,
            "Base High": round(base_high, 2),
            "Base Low": round(base_low, 2),
            "Base Width %": round(base_width, 2),
            "Daily Close": round(daily_close, 2),
            "Daily Volume Ratio": volume_ratio,
            "Weekly Trend Confirmed": True,
            "Daily EMA20": round(
                float(latest_daily["EMA20"]), 2
            ),
            "Daily ATR14": (
                round(float(latest_daily["ATR14"]), 2)
                if pd.notna(latest_daily["ATR14"])
                else None
            )
        }

        if (
            best_setup is None
            or result["Base Width %"] < best_setup["Base Width %"]
        ):
            best_setup = result

    return best_setup
