"""Research-only historical replay of the live BSE Trade Radar and Flat Base rules.

No live scanner files are changed. Replays completed daily candles only.
"""
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
import scanner_engines
from scanner_engines import scan_trade_radar_stock
from flat_base_quality_engine import detect_flat_base_quality
from flat_base_ranking import build_ranked_watchlists

OUT = Path("bse_scanner_replay")
SYMBOL = "BSE"
HISTORY_DAYS = 1900
TRADE_RADAR_CALENDAR_DAYS = 400
START_AUDIT = pd.Timestamp("2026-09-01")
DELAY = 0.5
IST = ZoneInfo("Asia/Kolkata")


def clean_candles(candles):
    df = pd.DataFrame(candles)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    df = df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    now = datetime.now(IST)
    if now.strftime("%H:%M") < "15:45":
        df = df[df["date"].dt.date < now.date()].copy()
    else:
        df = df[df["date"].dt.date <= now.date()].copy()
    return df.reset_index(drop=True)


def weekly_as_of(daily):
    """Same W-FRI aggregation as the live helper, but anchored to replay date."""
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date")
    if d.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    asof = d["date"].iloc[-1].date()
    d = d.set_index("date")
    weekly = d.resample("W-FRI").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum"
    }).dropna().reset_index()
    friday = asof + timedelta(days=(4 - asof.weekday()) % 7)
    if asof.weekday() < 4:
        weekly = weekly[weekly["date"].dt.date < friday]
    else:
        weekly = weekly[weekly["date"].dt.date <= friday]
    return weekly.reset_index(drop=True)


def trade_radar_replay(history):
    # Reuse the exact live scanner; only replace its weekly helper so historical
    # partial weeks are excluded relative to the replay date, not today's date.
    scanner_engines.convert_daily_to_weekly = weekly_as_of
    asof = history["date"].iloc[-1]
    radar_history = history[history["date"] >= asof - pd.Timedelta(days=TRADE_RADAR_CALENDAR_DAYS)].copy()
    result = scan_trade_radar_stock(kite=None, symbol=SYMBOL, candles=radar_history, token=1)
    keys = [
        "Signal", "Entry Readiness", "Weekly", "Weekly Failure Reason",
        "Weekly EMA20", "Weekly EMA50", "Weekly RSI", "Daily EMA Trend",
        "Daily EMA20", "Daily EMA50 Rising", "Daily ST", "EMA20 Distance %",
        "EMA20 Distance ATR", "Extension Status", "EMA20 Pullback Status",
        "Volume Confirmation", "Breakout Status", "Resistance Upside %",
        "T1 Reward/Risk", "Target Quality", "Target Status", "Price", "Data Date"
    ]
    return {k: result.get(k) for k in keys}


def flat_base_replay(history):
    # Production Flat Base ranking expects a Symbol column in its input frame.
    flat_history = history.copy()
    flat_history["Symbol"] = SYMBOL
    result, diag = detect_flat_base_quality(flat_history, return_diagnostics=True)
    # The quality engine returns pattern rows without Symbol; production ranking
    # requires Symbol to group and rank candidates.
    if result is not None and not result.empty:
        result = result.copy()
        result["Symbol"] = SYMBOL
    scored, swing, positional = build_ranked_watchlists(result)
    actions = []
    for frame, label in ((swing, "SWING"), (positional, "POSITIONAL")):
        if frame is not None and not frame.empty:
            for _, row in frame.iterrows():
                actions.append({
                    "Category": label,
                    "Action": row.get("Action"),
                    "Action Reason": row.get("Action Reason"),
                    "Setup Score": row.get("Setup Score"),
                    "Base Duration Weeks": row.get("Base Duration Weeks"),
                    "Base Width %": row.get("Base Width %"),
                    "Volume Contraction %": row.get("Volume Contraction %"),
                    "Base Position %": row.get("Base Position %"),
                    "Breakout Status": row.get("Breakout Status"),
                    "T1 Reward/Risk": row.get("Reward Risk Ratio")
                })
    selected = actions[0] if actions else {}
    # Also retain the best raw classification, even if hidden by watchlist rules.
    raw = {}
    if scored is not None and not scored.empty:
        first = scored.sort_values("Setup Score", ascending=False).iloc[0]
        raw = {
            "Best Raw Action": first.get("Action"),
            "Best Raw Reason": first.get("Action Reason"),
            "Best Raw Score": first.get("Setup Score"),
            "Best Raw Base Weeks": first.get("Base Duration Weeks"),
            "Best Raw Width %": first.get("Base Width %"),
            "Best Raw Volume Contraction %": first.get("Volume Contraction %"),
            "Best Raw Base Position %": first.get("Base Position %"),
            "Best Raw Breakout Status": first.get("Breakout Status")
        }
    return {
        "Flat Base Engine Status": diag.get("Status"),
        "Flat Base Failure Reason": diag.get("Failure Reason"),
        "Flat Base Daily Candles": diag.get("Daily Candles"),
        "Flat Base Weekly Candles": diag.get("Weekly Candles"),
        "Flat Base Available Base Weeks": diag.get("Base Weeks Available"),
        "Flat Base Weekly Trend": diag.get("Weekly Trend"),
        "Flat Base Weekly Close": diag.get("Weekly Close"),
        "Flat Base Weekly EMA20": diag.get("Weekly EMA20"),
        "Flat Base Weekly EMA50": diag.get("Weekly EMA50"),
        "Flat Base Duration Checks": diag.get("Duration Checks"),
        "Flat Base Position Passes": diag.get("Base Position Passed"),
        "Flat Base Display Category": selected.get("Category"),
        "Flat Base Display Action": selected.get("Action"),
        "Flat Base Display Reason": selected.get("Action Reason"),
        "Flat Base Display Score": selected.get("Setup Score"),
        "Flat Base Display Base Weeks": selected.get("Base Duration Weeks"),
        **raw
    }


def main():
    OUT.mkdir(exist_ok=True)
    global kite
    kite, profile = connect_zerodha()
    if kite is None:
        raise RuntimeError("Zerodha authentication failed.")
    token = get_instrument_token(kite, SYMBOL)
    if not token:
        raise RuntimeError("NSE instrument token not found for BSE.")
    candles = get_historical_data(
        kite, token, interval="day", days=HISTORY_DAYS, symbol=SYMBOL
    )
    history = clean_candles(candles)
    if history.empty:
        raise RuntimeError("No valid completed BSE daily candles.")
    audit_dates = history.loc[history["date"] >= START_AUDIT, "date"].tolist()
    rows, errors = [], []
    print(f"BSE valid candles: {len(history)}; replay dates: {len(audit_dates)}")
    for i, day in enumerate(audit_dates, 1):
        day_history = history[history["date"] <= day].copy().reset_index(drop=True)
        row = {"Date": day.date(), "Symbol": SYMBOL, "Close": float(day_history.iloc[-1]["close"])}
        try:
            row.update(trade_radar_replay(day_history))
        except Exception as exc:
            row["Trade Radar Error"] = str(exc)
            errors.append({"Date": day.date(), "Scanner": "Trade Radar", "Error": str(exc)})
        try:
            row.update(flat_base_replay(day_history))
        except Exception as exc:
            row["Flat Base Replay Error"] = str(exc)
            errors.append({"Date": day.date(), "Scanner": "Flat Base", "Error": str(exc)})
        rows.append(row)
        if i % 10 == 0 or i == len(audit_dates):
            print(f"Replayed {i}/{len(audit_dates)} dates through {day.date()}")
    daily = pd.DataFrame(rows)
    daily.to_csv(OUT / "bse_scanner_replay_daily.csv", index=False)
    pd.DataFrame(errors).to_csv(OUT / "bse_scanner_replay_errors.csv", index=False)
    if not daily.empty:
        summary = {
            "Symbol": SYMBOL,
            "First Replay Date": str(daily["Date"].iloc[0]),
            "Last Replay Date": str(daily["Date"].iloc[-1]),
            "Replay Sessions": len(daily),
            "Trade Radar BUY Sessions": int((daily["Signal"] == "BUY").sum()) if "Signal" in daily else 0,
            "Trade Radar STRONG WATCH Sessions": int((daily["Signal"] == "STRONG WATCH").sum()) if "Signal" in daily else 0,
            "Trade Radar Pullback Watch Sessions": int((daily["Signal"] == "PULLBACK WATCH").sum()) if "Signal" in daily else 0,
            "Flat Base BUY Display Sessions": int((daily["Flat Base Display Action"] == "BUY").sum()) if "Flat Base Display Action" in daily else 0,
            "Flat Base STRONG WATCH Display Sessions": int((daily["Flat Base Display Action"] == "STRONG WATCH").sum()) if "Flat Base Display Action" in daily else 0,
            "Trade Radar Errors": int(daily.get("Trade Radar Error", pd.Series(dtype=str)).notna().sum()),
            "Flat Base Errors": int(daily.get("Flat Base Replay Error", pd.Series(dtype=str)).notna().sum())
        }
        pd.DataFrame([summary]).to_csv(OUT / "bse_scanner_replay_summary.csv", index=False)
        print(pd.DataFrame([summary]).to_string(index=False))
        print("\nLatest replay row:")
        print(daily.tail(1).T.to_string(header=False))
    (OUT / "methodology.txt").write_text(
        "Research-only replay of the current main-branch Trade Radar scanner_engines.scan_trade_radar_stock "
        "and Flat Base quality/ranking engines. Trade Radar receives its live 400-calendar-day input window; "
        "Flat Base receives the full 1900-calendar-day history. Historical dates are replayed using only candles "
        "available through that date. Trade Radar weekly aggregation is anchored to each replay date so a partial "
        "week is excluded Monday-Thursday and included Friday, matching the live weekly completion rule. Flat Base "
        "uses its production diagnostics and ranking functions. This is a historical decision audit, not a trading "
        "backtest, does not test returns after signals, and does not alter any live app. The current scanner code "
        "is replayed against historical data; it is not necessarily the exact code version deployed on each date. "
        "The 18-Dec-2026 candle is excluded if the run starts before 15:45 IST.\n",
        encoding="utf-8"
    )
    print(f"Audit files written to {OUT.resolve()}")


if __name__ == "__main__":
    main()
