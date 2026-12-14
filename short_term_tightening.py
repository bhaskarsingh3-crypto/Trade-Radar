"""Independent short-term tightening detector (research-only).

Designed to flag 5-15 session consolidations before a breakout. It does
not place orders and is intentionally not wired into production dashboards.
"""
import numpy as np
import pandas as pd

MIN_HISTORY = 70
MIN_TIGHTENING_SESSIONS = 5
MAX_TIGHTENING_SESSIONS = 15
BREAKOUT_VOLUME_MULTIPLIER = 1.5


def prepare_data(daily_df):
    if daily_df is None or daily_df.empty:
        return None
    columns = {str(c).strip().lower(): c for c in daily_df.columns}
    required = ("open", "high", "low", "close", "volume")
    if any(c not in columns for c in required):
        return None
    rename = {columns[c]: c.title() for c in required}
    if "date" in columns:
        rename[columns["date"]] = "Date"
    df = daily_df.rename(columns=rename).copy()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    df = df.reset_index(drop=True)
    if len(df) < MIN_HISTORY or (df[["Open", "High", "Low", "Close"]] <= 0).any().any():
        return None
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["Daily Range %"] = (df["High"] - df["Low"]) / df["Close"] * 100
    return df


def detect_short_term_tightening(daily_df):
    """Return one candidate dict, or None. Input must contain completed candles."""
    df = prepare_data(daily_df)
    if df is None:
        return None

    latest = df.iloc[-1]
    # A confirmed breakout day can distort contraction statistics. Measure
    # the five-session shelf immediately before it; otherwise include today.
    pivot = float(df["High"].iloc[-16:-1].max())
    close = float(latest["Close"])
    average_volume_20 = float(df["Volume"].iloc[-21:-1].mean())
    breakout_volume_ratio = (
        float(latest["Volume"]) / average_volume_20
        if average_volume_20 > 0 else None
    )
    breakout_confirmed = (
        close > pivot and breakout_volume_ratio is not None
        and breakout_volume_ratio >= BREAKOUT_VOLUME_MULTIPLIER
    )
    recent = df.iloc[-6:-1] if breakout_confirmed else df.iloc[-5:]
    prior = df.iloc[-16:-6] if breakout_confirmed else df.iloc[-15:-5]
    if len(prior) != 10 or len(recent) != 5:
        return None

    recent_width = (recent["High"].max() - recent["Low"].min()) / latest["Close"] * 100
    prior_width = (prior["High"].max() - prior["Low"].min()) / latest["Close"] * 100
    recent_daily_range = recent["Daily Range %"].mean()
    prior_daily_range = prior["Daily Range %"].mean()

    if prior_width <= 0 or prior_daily_range <= 0:
        return None

    width_contraction_pct = (1 - recent_width / prior_width) * 100
    range_contraction_pct = (1 - recent_daily_range / prior_daily_range) * 100

    trend_ok = (
        latest["Close"] > latest["EMA20"]
        and latest["EMA20"] > latest["EMA50"]
    )
    # Watch candidates must be close to the pivot. A genuine volume-backed
    # breakout is allowed above it and is classified separately.
    distance_to_pivot_pct = (pivot - close) / pivot * 100
    near_pivot = 0.0 <= distance_to_pivot_pct <= 3.0

    prior_volume = float(df["Volume"].iloc[-15:-5].mean())
    recent_volume = float(recent["Volume"].mean())
    volume_contraction_pct = (
        (1 - recent_volume / prior_volume) * 100 if prior_volume > 0 else np.nan
    )

    # A candidate needs both price-range contraction and quieter volume.
    if not (
        trend_ok
        and width_contraction_pct >= 20
        and range_contraction_pct >= 15
        and volume_contraction_pct >= 5
        and (near_pivot or breakout_confirmed)
    ):
        return None

    if breakout_confirmed:
        status = "BUY CANDIDATE - BREAKOUT CONFIRMED"
    else:
        status = "STRONG WATCH - TIGHTENING"

    return {
        "Pattern": "SHORT-TERM TIGHTENING",
        "Status": status,
        "Date": latest["Date"] if "Date" in df.columns else None,
        "Close": round(close, 2),
        "Pivot": round(pivot, 2),
        "Distance to Pivot %": round(distance_to_pivot_pct, 2),
        "Recent Width %": round(recent_width, 2),
        "Prior Width %": round(prior_width, 2),
        "Width Contraction %": round(width_contraction_pct, 2),
        "Daily Range Contraction %": round(range_contraction_pct, 2),
        "Volume Contraction %": round(volume_contraction_pct, 2),
        "Breakout Volume Ratio": (
            round(breakout_volume_ratio, 2)
            if breakout_volume_ratio is not None else None
        ),
        "Details": "5-session tightening versus preceding 10 sessions; trend and pivot proximity confirmed."
    }
