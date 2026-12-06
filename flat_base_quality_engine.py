
import pandas as pd
import numpy as np

# ==========================================
# FLAT BASE QUALITY ENGINE V3
# Corrected historical base and breakout logic
# Original qualification thresholds retained
# Independent research module
# ==========================================

MIN_DAILY_HISTORY = 350
MIN_WEEKLY_HISTORY = 65

BASE_LENGTHS_WEEKS = [20, 30, 40, 50, 60, 80, 100]


# ==========================================
# DAILY DATA PREPARATION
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
        "date", "open", "high",
        "low", "close", "volume"
    ]

    if not all(col in column_map for col in required):
        return None

    rename_map = {
        column_map[col]: col.title()
        for col in required
    }

    df = df.rename(columns=rename_map)

    df["Date"] = pd.to_datetime(
        df["Date"], errors="coerce"
    )

    if df["Date"].dt.tz is not None:
        df["Date"] = (
            df["Date"]
            .dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
        )

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df = df.dropna(
        subset=[
            "Date", "Open", "High",
            "Low", "Close", "Volume"
        ]
    )

    df = df.sort_values("Date")

    df = df.drop_duplicates(
        subset=["Date"], keep="last"
    ).reset_index(drop=True)

    df = df[
        (df["Open"] > 0)
        & (df["High"] > 0)
        & (df["Low"] > 0)
        & (df["Close"] > 0)
        & (df["Volume"] >= 0)
    ].reset_index(drop=True)

    if len(df) < MIN_DAILY_HISTORY:
        return None

    df["EMA20"] = df["Close"].ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = df["Close"].ewm(
        span=50, adjust=False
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
# WEEKLY DATA PREPARATION
# ==========================================

def prepare_quality_weekly_data(daily_df):

    if daily_df is None or daily_df.empty:
        return None

    df = daily_df.copy().set_index("Date")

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
        span=20, adjust=False
    ).mean()

    weekly["EMA50"] = weekly["Close"].ewm(
        span=50, adjust=False
    ).mean()

    return weekly


# ==========================================
# VOLUME
# ==========================================

def calculate_daily_volume_ratio(daily_df):

    if daily_df is None or len(daily_df) < 21:
        return None

    average_volume = (
        daily_df["Volume"].iloc[-21:-1].mean()
    )

    current_volume = daily_df["Volume"].iloc[-1]

    if pd.isna(average_volume) or average_volume <= 0:
        return None

    return round(
        float(current_volume / average_volume), 3
    )


# ==========================================
# DURATION CATEGORY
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
# BASE QUALITY METRICS
# Original calculations retained in V3
# ==========================================

def calculate_base_quality_metrics(base):

    length = len(base)

    if length < 4:
        return None

    base_high = float(base["High"].max())
    base_low = float(base["Low"].min())

    if base_low <= 0 or base_high <= base_low:
        return None

    base_width_pct = (
        (base_high - base_low) / base_low * 100
    )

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
            second_half_volume / first_half_volume
        )

        volume_contraction_pct = (
            1 - volume_contraction_ratio
        ) * 100

    else:
        volume_contraction_ratio = None
        volume_contraction_pct = None

    first_half_range_pct = (
        (
            (first_half["High"] - first_half["Low"])
            / first_half["Close"]
        ) * 100
    ).mean()

    second_half_range_pct = (
        (
            (second_half["High"] - second_half["Low"])
            / second_half["Close"]
        ) * 100
    ).mean()

    if (
        pd.notna(first_half_range_pct)
        and first_half_range_pct > 0
        and pd.notna(second_half_range_pct)
    ):

        tightening_ratio = (
            second_half_range_pct / first_half_range_pct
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
# MAIN DETECTION ENGINE V3
# ==========================================

def detect_flat_base_quality(
    daily_df,
    return_diagnostics=False
):

    diagnostics = {
        "Status": "NOT ANALYSED",
        "Daily Candles": 0,
        "Weekly Candles": 0,
        "Base Weeks Available": 0,
        "Signal Week Excluded": True,
        "Weekly Trend": "NOT CHECKED",
        "Weekly Close": None,
        "Weekly EMA20": None,
        "Weekly EMA50": None,
        "Duration Checks": 0,
        "Base Position Passed": 0,
        "Base Position Failed": 0,
        "Invalid Base Metrics": 0,
        "Failure Reason": ""
    }

    def finish(result):

        if return_diagnostics:
            return result, diagnostics

        return result

    # Prepare daily data

    daily = prepare_quality_daily_data(daily_df)

    if daily is None:

        diagnostics["Status"] = "REJECTED"

        diagnostics["Failure Reason"] = (
            "Insufficient history (<350 candles), "
            "invalid columns or invalid daily data"
        )

        return finish(pd.DataFrame())

    diagnostics["Daily Candles"] = len(daily)

    # Prepare weekly data

    weekly = prepare_quality_weekly_data(daily)

    if weekly is None:

        diagnostics["Status"] = "REJECTED"

        diagnostics["Failure Reason"] = (
            "Insufficient weekly history (<65 candles)"
        )

        return finish(pd.DataFrame())

    latest_daily = daily.iloc[-1]

    signal_date = pd.Timestamp(
        latest_daily["Date"]
    )

    # Friday ending date of the signal week

    signal_week_end = (
        signal_date
        + pd.Timedelta(
            days=(4 - signal_date.weekday()) % 7
        )
    ).normalize()

    # ======================================
    # COMPLETED WEEKLY DATA
    # ======================================

    # On Friday, include the current completed
    # week for weekly trend confirmation.
    #
    # Monday-Thursday: exclude the incomplete
    # current week from weekly trend confirmation.

    if signal_date.weekday() == 4:

        weekly_before_signal = weekly[
            weekly["Date"] <= signal_week_end
        ].copy()

    else:

        weekly_before_signal = weekly[
            weekly["Date"] < signal_week_end
        ].copy()

    diagnostics["Weekly Candles"] = len(
        weekly_before_signal
    )

    if len(weekly_before_signal) < MIN_WEEKLY_HISTORY:

        diagnostics["Status"] = "REJECTED"

        diagnostics["Failure Reason"] = (
            "Insufficient completed weekly history (<65 candles)"
        )

        return finish(pd.DataFrame())

    # Latest completed weekly candle for trend

    latest_weekly = weekly_before_signal.iloc[-1]

    diagnostics["Weekly Close"] = round(
        float(latest_weekly["Close"]), 2
    )

    diagnostics["Weekly EMA20"] = round(
        float(latest_weekly["EMA20"]), 2
    )

    diagnostics["Weekly EMA50"] = round(
        float(latest_weekly["EMA50"]), 2
    )

    weekly_trend_ok = (
        latest_weekly["Close"] > latest_weekly["EMA20"]
        and latest_weekly["EMA20"] > latest_weekly["EMA50"]
    )

    if not weekly_trend_ok:

        diagnostics["Status"] = "REJECTED"
        diagnostics["Weekly Trend"] = "FAILED"

        diagnostics["Failure Reason"] = (
            "Weekly trend failed: require Close > EMA20 > EMA50"
        )

        return finish(pd.DataFrame())

    diagnostics["Weekly Trend"] = "PASSED"

    daily_close = float(
        latest_daily["Close"]
    )

    volume_ratio = calculate_daily_volume_ratio(
        daily
    )

    # ======================================
    # CRITICAL V3 CORRECTION
    # EXCLUDE SIGNAL WEEK FROM BASE
    # ======================================

    # The signal week's high and low must not
    # be part of the historical base.
    #
    # Otherwise, on Friday, the current week's
    # high can raise the pivot and prevent a
    # genuine Friday breakout from being detected.

    base_history = weekly_before_signal[
        weekly_before_signal["Date"] < signal_week_end
    ].copy()

    base_history = (
        base_history.sort_values("Date")
        .reset_index(drop=True)
    )

    diagnostics["Base Weeks Available"] = len(
        base_history
    )

    results = []

    # ======================================
    # TEST BASE DURATIONS
    # ======================================

    for length in BASE_LENGTHS_WEEKS:

        if len(base_history) < length:
            continue

        diagnostics["Duration Checks"] += 1

        # Only historical weeks are used here.
        base = base_history.iloc[-length:].copy()

        metrics = calculate_base_quality_metrics(
            base
        )

        if metrics is None:

            diagnostics["Invalid Base Metrics"] += 1

            continue

        base_high = metrics["Base High"]
        base_low = metrics["Base Low"]

        # Base position uses latest completed
        # weekly close, not the signal week's high.

        base_position = (
            (
                float(latest_weekly["Close"]) - base_low
            )
            / (base_high - base_low)
            * 100
        )

        if base_position < 70:

            diagnostics["Base Position Failed"] += 1

            continue

        diagnostics["Base Position Passed"] += 1

        # ==================================
        # CORRECTED BREAKOUT DETECTION
        # ==================================

        # Daily close is compared against the
        # historical base high, excluding the
        # entire signal week.

        breakout = daily_close > base_high

        if breakout and volume_ratio is not None:

            if volume_ratio >= 1.5:

                breakout_status = "BREAKOUT CONFIRMED"

            else:

                breakout_status = "BREAKOUT - LOW VOLUME"

        elif breakout:

            breakout_status = (
                "BREAKOUT - VOLUME UNAVAILABLE"
            )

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
            ),

            "Base Start Date": base["Date"].iloc[0],

            "Base End Date": base["Date"].iloc[-1],

            "Base Weeks Used": len(base),

            "Signal Week Excluded": True
        }

        result.update(metrics)

        results.append(result)

    result_df = pd.DataFrame(results)

    # ======================================
    # DIAGNOSTICS
    # ======================================

    if not results:

        diagnostics["Status"] = "REJECTED"

        if diagnostics["Duration Checks"] == 0:

            diagnostics["Failure Reason"] = (
                "Insufficient historical base weeks "
                "for configured durations"
            )

        elif diagnostics["Base Position Passed"] == 0:

            diagnostics["Failure Reason"] = (
                "All evaluated bases failed the "
                "70% base-position condition"
            )

        else:

            diagnostics["Failure Reason"] = (
                "Base metrics were invalid for all "
                "evaluated durations"
            )

    else:

        diagnostics["Status"] = "QUALIFIED"

        diagnostics["Failure Reason"] = (
            "At least one historical base qualified"
        )

    return finish(result_df)
