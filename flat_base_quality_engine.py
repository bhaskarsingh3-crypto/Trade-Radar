
import pandas as pd
import numpy as np

# ==========================================
# FLAT BASE QUALITY ENGINE V4
# Gap-aware data preparation
# Original strategy thresholds retained
# ==========================================

MIN_DAILY_HISTORY = 350
MIN_WEEKLY_HISTORY = 65

BASE_LENGTHS_WEEKS = [20, 30, 40, 50, 60, 80, 100]
MAX_GAP_DAYS = 7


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

    # Preserve shared data-layer gap metadata.
    if "_data_gap_before" not in df.columns:
        df["_data_gap_before"] = False

    if "_data_gap_days" not in df.columns:
        df["_data_gap_days"] = 0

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

    df["_data_gap_before"] = (
        df["_data_gap_before"]
        .fillna(False)
        .astype(bool)
    )

    df["_data_gap_days"] = pd.to_numeric(
        df["_data_gap_days"], errors="coerce"
    ).fillna(0)

    # Remove rows with invalid dates.
    df = df.dropna(subset=["Date"]).copy()

    if df.empty:
        return None

    df = (
        df.sort_values("Date")
        .drop_duplicates("Date", keep="last")
        .reset_index(drop=True)
    )

    # Validate OHLCV. Never repair or alter source prices.
    values = df[
        ["Open", "High", "Low", "Close", "Volume"]
    ].to_numpy(dtype=float)

    finite = np.isfinite(values).all(axis=1)

    max_ohlc = df[
        ["Open", "Close", "Low"]
    ].max(axis=1).to_numpy()

    min_ohlc = df[
        ["Open", "Close", "High"]
    ].min(axis=1).to_numpy()

    valid = (
        finite
        & (df["Open"].to_numpy() > 0)
        & (df["High"].to_numpy() > 0)
        & (df["Low"].to_numpy() > 0)
        & (df["Close"].to_numpy() > 0)
        & (df["Volume"].to_numpy() >= 0)
        & (df["High"].to_numpy() >= max_ohlc)
        & (df["Low"].to_numpy() <= min_ohlc)
    )

    # An invalid row creates a boundary before the next valid row.
    pending_invalid = False
    boundary_flags = []

    for is_valid, existing_flag in zip(
        valid,
        df["_data_gap_before"].to_numpy()
    ):

        if not is_valid:
            pending_invalid = True
            boundary_flags.append(False)
            continue

        boundary_flags.append(
            bool(existing_flag) or pending_invalid
        )

        pending_invalid = False

    df["_data_gap_before"] = boundary_flags

    # Exclude invalid candles from calculations.
    df = df.loc[valid].copy().reset_index(drop=True)

    if df.empty:
        return None

    # Detect long gaps between remaining valid candles.
    actual_gap_days = (
        df["Date"].diff().dt.total_seconds() / 86400
    ).fillna(0)

    long_gap = actual_gap_days > MAX_GAP_DAYS

    df["_data_gap_days"] = np.maximum(
        df["_data_gap_days"].to_numpy(dtype=float),
        actual_gap_days.to_numpy(dtype=float)
    )

    df["_data_gap_before"] = (
        df["_data_gap_before"].to_numpy(dtype=bool)
        | long_gap.to_numpy(dtype=bool)
    )

    # Assign a new segment at every boundary.
    df["_segment_id"] = (
        df["_data_gap_before"].astype(int).cumsum()
    )

    # Calculate indicators independently per segment.
    df["EMA20"] = np.nan
    df["EMA50"] = np.nan
    df["ATR14"] = np.nan

    for segment_id, indexes in df.groupby(
        "_segment_id", sort=True
    ).groups.items():

        segment = df.loc[indexes]

        df.loc[indexes, "EMA20"] = (
            segment["Close"]
            .ewm(span=20, adjust=False)
            .mean()
        )

        df.loc[indexes, "EMA50"] = (
            segment["Close"]
            .ewm(span=50, adjust=False)
            .mean()
        )

        previous_close = segment["Close"].shift(1)

        true_range = pd.concat(
            [
                segment["High"] - segment["Low"],
                (segment["High"] - previous_close).abs(),
                (segment["Low"] - previous_close).abs()
            ],
            axis=1
        ).max(axis=1)

        df.loc[indexes, "ATR14"] = (
            true_range.rolling(14).mean()
        )

    return df.reset_index(drop=True)


# ==========================================
# WEEKLY DATA PREPARATION
# ==========================================

def prepare_quality_weekly_data(daily_df):

    if daily_df is None or daily_df.empty:
        return None

    if "_segment_id" not in daily_df.columns:
        return None

    weekly_parts = []

    for segment_id, segment in daily_df.groupby(
        "_segment_id", sort=True
    ):

        segment = (
            segment.sort_values("Date")
            .set_index("Date")
        )

        weekly = segment.resample("W-FRI").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        }).dropna(
            subset=["Open", "High", "Low", "Close"]
        )

        if weekly.empty:
            continue

        weekly = weekly.reset_index()

        # Exclude the first potentially partial week
        # after a data boundary.
        if int(segment_id) > 0:
            weekly = weekly.iloc[1:].copy()

        if weekly.empty:
            continue

        weekly["_segment_id"] = int(segment_id)

        weekly["EMA20"] = (
            weekly["Close"]
            .ewm(span=20, adjust=False)
            .mean()
        )

        weekly["EMA50"] = (
            weekly["Close"]
            .ewm(span=50, adjust=False)
            .mean()
        )

        weekly_parts.append(weekly)

    if not weekly_parts:
        return None

    result = (
        pd.concat(weekly_parts, ignore_index=True)
        .sort_values(["Date", "_segment_id"])
        .reset_index(drop=True)
    )

    if len(result) < MIN_WEEKLY_HISTORY:
        return None

    return result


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
# Original calculations retained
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
# MAIN DETECTION ENGINE V4
# Latest segment only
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

    daily = prepare_quality_daily_data(daily_df)

    if daily is None:

        diagnostics["Status"] = "REJECTED"
        diagnostics["Failure Reason"] = (
            "Invalid daily data or no valid candles"
        )

        return finish(pd.DataFrame())

    # Only use the latest continuous segment.
    latest_segment_id = daily["_segment_id"].iloc[-1]

    daily = daily[
        daily["_segment_id"] == latest_segment_id
    ].copy().reset_index(drop=True)

    diagnostics["Daily Candles"] = len(daily)

    if len(daily) < MIN_DAILY_HISTORY:

        diagnostics["Status"] = "REJECTED"
        diagnostics["Failure Reason"] = (
            "Insufficient continuous daily history (<350 candles)"
        )

        return finish(pd.DataFrame())

    weekly_all = prepare_quality_weekly_data(
        prepare_quality_daily_data(daily_df)
    )

    if weekly_all is None:

        diagnostics["Status"] = "REJECTED"
        diagnostics["Failure Reason"] = (
            "Insufficient weekly history"
        )

        return finish(pd.DataFrame())

    weekly = weekly_all[
        weekly_all["_segment_id"] == latest_segment_id
    ].copy().reset_index(drop=True)

    latest_daily = daily.iloc[-1]

    signal_date = pd.Timestamp(latest_daily["Date"])

    signal_week_end = (
        signal_date
        + pd.Timedelta(
            days=(4 - signal_date.weekday()) % 7
        )
    ).normalize()

    # Friday includes the current completed week.
    # Monday-Thursday excludes the incomplete week.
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
            "Insufficient continuous completed weekly history (<65 candles)"
        )

        return finish(pd.DataFrame())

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

    daily_close = float(latest_daily["Close"])

    volume_ratio = calculate_daily_volume_ratio(daily)

    # Exclude the signal week from the historical base.
    base_history = weekly_before_signal[
        weekly_before_signal["Date"] < signal_week_end
    ].copy()

    base_history = (
        base_history.sort_values("Date")
        .reset_index(drop=True)
    )

    diagnostics["Base Weeks Available"] = len(base_history)

    results = []

    for length in BASE_LENGTHS_WEEKS:

        if len(base_history) < length:
            continue

        diagnostics["Duration Checks"] += 1

        base = base_history.iloc[-length:].copy()

        # Explicitly verify that the base is one segment.
        if base["_segment_id"].nunique() != 1:
            continue

        metrics = calculate_base_quality_metrics(base)

        if metrics is None:

            diagnostics["Invalid Base Metrics"] += 1
            continue

        base_high = metrics["Base High"]
        base_low = metrics["Base Low"]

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

            "Daily Close": round(daily_close, 2),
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
