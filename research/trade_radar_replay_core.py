"""Research-only helpers for point-in-time Trade Radar replay.

This module deliberately does not import Streamlit or alter production scanner
behaviour. It provides date-aware weekly aggregation and the corrected ranking
branch for isolated comparison tests.
"""
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

IST = ZoneInfo("Asia/Kolkata")


def completed_weekly_asof(daily_df, as_of, after_close=False):
    """Aggregate only weekly candles complete at the requested historical time.

    A Friday candle is complete only after 15:45 IST. On other weekdays,
    the most recent completed Friday is the cutoff. Holidays are naturally
    handled because resampling produces no candle where no data exists.
    """
    if daily_df is None or daily_df.empty:
        return pd.DataFrame()

    stamp = pd.Timestamp(as_of)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(IST).tz_localize(None)
    day = stamp.date()

    if isinstance(as_of, datetime) and as_of.tzinfo is not None:
        local = as_of.astimezone(IST)
        friday_closed = local.weekday() == 4 and (
            local.time() >= time(15, 45)
        )
    else:
        friday_closed = day.weekday() == 4 and after_close

    days_since_friday = (day.weekday() - 4) % 7
    cutoff = day - timedelta(days=days_since_friday)
    if day.weekday() == 4 and not friday_closed:
        cutoff -= timedelta(days=7)

    df = daily_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"].dt.date <= day].sort_values("date")
    if df.empty:
        return pd.DataFrame()

    weekly = (
        df.set_index("date")
        .resample("W-FRI")
        .agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        })
        .dropna()
        .reset_index()
    )
    return weekly[weekly["date"].dt.date <= cutoff].copy().reset_index(drop=True)


def ema20_distance_score(distance_pct):
    """Return the existing intended score bands without unreachable branches."""
    if pd.isna(distance_pct):
        return 0, None
    distance = float(distance_pct)
    if 5 < distance <= 7:
        return 10, "EMA20 entry zone +10"
    if 4 < distance <= 5:
        return 5, "Acceptable EMA20 distance +5"
    if distance > 0:
        return 5, "Price above EMA20 +5"
    return 0, None
