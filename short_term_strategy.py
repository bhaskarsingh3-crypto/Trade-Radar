"""Backtested Short-Term EMA20 pullback strategy with ADX and Nifty 500 breadth filters."""
from datetime import datetime, time
from zoneinfo import ZoneInfo

import math
import numpy as np
import pandas as pd

from momentum_engine import completed_daily_data

IST = ZoneInfo("Asia/Kolkata")
MIN_BREADTH_PCT = 60.0
MIN_BREADTH_COVERAGE = 450
MAX_POSITIONS = 3
POSITION_FRACTION = 0.20
HOLDING_SESSIONS = 20


def calculate_nifty500_breadth(history, expected_count=500):
    """Calculate current-session breadth from completed candles and valid EMA200s.

    Only constituents with a valid EMA200 and a print on the common latest
    completed session enter the denominator. Fail closed when coverage is low.
    """
    observations = []
    for symbol, candles in history.items():
        daily = completed_daily_data(candles)
        if len(daily) < 200:
            continue
        close = daily["close"].astype(float)
        ema200 = close.ewm(span=200, adjust=False, min_periods=200).mean()
        if pd.isna(ema200.iloc[-1]):
            continue
        observations.append({
            "Symbol": symbol,
            "Date": pd.Timestamp(daily["date"].iloc[-1]).date(),
            "Above 200 EMA": bool(close.iloc[-1] > ema200.iloc[-1]),
        })

    if not observations:
        return {
            "valid": False, "breadth_pct": None, "eligible_count": 0,
            "universe_count": int(expected_count), "date": None,
            "error": "No Nifty 500 constituents have a valid completed EMA200 observation.",
        }

    latest_date = max(row["Date"] for row in observations)
    same_session = [row for row in observations if row["Date"] == latest_date]
    eligible_count = len(same_session)
    minimum_required = min(int(expected_count), max(MIN_BREADTH_COVERAGE, math.ceil(expected_count * 0.90)))
    if eligible_count < minimum_required:
        return {
            "valid": False, "breadth_pct": None, "eligible_count": eligible_count,
            "universe_count": int(expected_count), "date": latest_date.isoformat(),
            "error": (
                f"Nifty 500 breadth coverage is only {eligible_count}/{expected_count} "
                f"on {latest_date.isoformat()}; at least {minimum_required} same-session "
                "EMA200 observations are required. Short-Term signals are withheld."
            ),
        }

    breadth_pct = 100.0 * sum(row["Above 200 EMA"] for row in same_session) / eligible_count
    return {
        "valid": True, "breadth_pct": round(breadth_pct, 2),
        "eligible_count": eligible_count, "universe_count": int(expected_count),
        "date": latest_date.isoformat(), "error": None,
    }


def evaluate(symbol, candles, breadth_info):
    d = completed_daily_data(candles)
    if d.empty or len(d) < 220:
        return None

    c, h, l = d["close"].astype(float), d["high"].astype(float), d["low"].astype(float)
    e20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
    e50 = c.ewm(span=50, adjust=False, min_periods=50).mean()
    e200 = c.ewm(span=200, adjust=False, min_periods=200).mean()
    prev_c = c.shift()
    tr = pd.concat([(h-l), (h-prev_c).abs(), (l-prev_c).abs()], axis=1).max(axis=1)
    up, down = h.diff(), -l.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr
    dx = 100 * (plus_di-minus_di).abs() / (plus_di+minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean()

    baseline = (
        (c > e50) & (e50 > e200) & (e50 > e50.shift(10))
        & (l <= e20) & (c > e20) & (c > prev_c)
    )
    if not bool(baseline.iloc[-1]):
        return None
    latest_adx = float(adx.iloc[-1]) if pd.notna(adx.iloc[-1]) else None
    if latest_adx is None or latest_adx <= 25:
        return None
    breadth_pct = breadth_info.get("breadth_pct")
    if breadth_pct is None or breadth_pct < MIN_BREADTH_PCT:
        return None

    now = datetime.now(IST)
    raw = pd.DataFrame(candles)
    raw_dates = pd.to_datetime(raw["date"], errors="coerce")
    if raw_dates.dt.tz is not None:
        raw_dates = raw_dates.dt.tz_convert(IST).dt.tz_localize(None)
    current = raw.loc[raw_dates.dt.date == now.date()]
    entry_date, entry_open = None, None
    if not current.empty and pd.Timestamp(d["date"].iloc[-1]).date() < now.date():
        entry_date = now.date().isoformat()
        entry_open = float(current.iloc[0]["open"])

    return {
        "Symbol": symbol,
        "Signal date": str(pd.Timestamp(d["date"].iloc[-1]).date()),
        "Entry date": entry_date,
        "Entry reference": round(entry_open, 2) if entry_open is not None else None,
        "Reference Close": round(float(c.iloc[-1]), 2),
        "ADX (14)": round(latest_adx, 2),
        "Nifty 500 breadth %": breadth_pct,
        "Breadth date": breadth_info.get("date"),
        "Signal ATR": round(float(atr.iloc[-1]), 2),
        "63-session momentum %": round(float((c.iloc[-1] / c.iloc[-64] - 1) * 100), 2),
        "Position size %": POSITION_FRACTION * 100,
        "Maximum holding sessions": HOLDING_SESSIONS,
    }


def display_status(row, now=None):
    """A confirmed current-session open is needed; stale snapshots cannot remain actionable."""
    now = now or datetime.now(IST)
    entry = row.get("Entry date")
    if entry:
        entry = pd.Timestamp(entry).date()
        if entry < now.date() or (entry == now.date() and now.time() >= time(15, 30)):
            return "EXPIRED"
        if entry == now.date() and time(9, 15) <= now.time() < time(15, 30):
            return "BUY CANDIDATE"
    signal = pd.Timestamp(row["Signal date"]).date()
    if signal < now.date() and now.time() >= time(15, 30):
        return "EXPIRED"
    return "WAIT"


def build_short_term_results(history, breadth_info):
    rows, errors = [], []
    if not breadth_info or not breadth_info.get("valid"):
        errors.append({
            "Symbol": "NIFTY 500 BREADTH",
            "Error": (breadth_info or {}).get("error") or "Market breadth unavailable; no signals generated.",
        })
        return rows, errors
    if breadth_info["breadth_pct"] < MIN_BREADTH_PCT:
        return rows, errors

    for symbol, candles in history.items():
        try:
            row = evaluate(symbol, candles, breadth_info)
            if row:
                rows.append(row)
        except Exception as exc:
            errors.append({"Symbol": symbol, "Error": str(exc)})
    rows.sort(key=lambda row: (-row["63-session momentum %"], row["Symbol"]))
    # The researched portfolio takes no more than three simultaneous positions.
    return rows[:MAX_POSITIONS], errors


def diagnose_short_term_filters(history, breadth_info):
    """Return transparent funnel counts when the scanner produces few/no setups."""
    counts = {
        "Downloaded symbols": len(history or {}),
        "Usable history (220+ sessions)": 0,
        "Uptrend + EMA20 pullback": 0,
        "ADX above 25": 0,
        "Passed Nifty 500 breadth": 0,
        "Final qualifying signals": 0,
    }
    if not breadth_info or not breadth_info.get("valid"):
        return counts
    breadth_ok = breadth_info.get("breadth_pct") is not None and breadth_info["breadth_pct"] >= MIN_BREADTH_PCT
    for _, candles in (history or {}).items():
        try:
            d = completed_daily_data(candles)
            if d.empty or len(d) < 220:
                continue
            counts["Usable history (220+ sessions)"] += 1
            c, h, l = d["close"].astype(float), d["high"].astype(float), d["low"].astype(float)
            e20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
            e50 = c.ewm(span=50, adjust=False, min_periods=50).mean()
            e200 = c.ewm(span=200, adjust=False, min_periods=200).mean()
            prev_c = c.shift()
            baseline = bool(
                (c.iloc[-1] > e50.iloc[-1]) and (e50.iloc[-1] > e200.iloc[-1])
                and (e50.iloc[-1] > e50.iloc[-11])
                and (l.iloc[-1] <= e20.iloc[-1]) and (c.iloc[-1] > e20.iloc[-1])
                and (c.iloc[-1] > prev_c.iloc[-1])
            )
            if not baseline:
                continue
            counts["Uptrend + EMA20 pullback"] += 1
            tr = pd.concat([(h-l), (h-prev_c).abs(), (l-prev_c).abs()], axis=1).max(axis=1)
            up, down = h.diff(), -l.diff()
            plus_dm = up.where((up > down) & (up > 0), 0.0)
            minus_dm = down.where((down > up) & (down > 0), 0.0)
            atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
            plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr
            minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr
            dx = 100 * (plus_di-minus_di).abs() / (plus_di+minus_di).replace(0, np.nan)
            adx = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
            if pd.isna(adx.iloc[-1]) or float(adx.iloc[-1]) <= 25:
                continue
            counts["ADX above 25"] += 1
            if not breadth_ok:
                continue
            counts["Passed Nifty 500 breadth"] += 1
            counts["Final qualifying signals"] += 1
        except Exception:
            continue
    return counts
