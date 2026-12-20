"""Pure weekly EMA21 long-term signal engine shared by Scan All and the tracker page."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from long_term_entry_filters import quality_entry_metrics

IST = ZoneInfo("Asia/Kolkata")

def _completed_daily(candles):
    if not candles:
        return pd.DataFrame()
    d = pd.DataFrame(candles)
    if d.empty or "date" not in d:
        return pd.DataFrame()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    if d["date"].dt.tz is not None:
        d["date"] = d["date"].dt.tz_convert(IST).dt.tz_localize(None)
    d = d.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")
    now = datetime.now(IST)
    if (now.hour, now.minute) < (15, 45):
        d = d[d["date"].dt.date < now.date()]
    for c in ["open", "high", "low", "close", "volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d.dropna(subset=["open", "high", "low", "close"]).query("close > 0").reset_index(drop=True)

def _weekly_bars(daily):
    x = daily.set_index("date").sort_index()
    w = x.resample("W-FRI").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum")
    ).dropna(subset=["open", "high", "low", "close"])
    now = datetime.now(IST)
    monday = pd.Timestamp(now.date() - timedelta(days=now.weekday()))
    # After Friday close and throughout the weekend, advance to next week's entry window.
    if now.weekday() >= 5 or (now.weekday() == 4 and (now.hour, now.minute) >= (15, 45)):
        monday += pd.Timedelta(days=7)
    completed = w[w.index < monday].copy()
    if len(completed) < 60:
        return completed, pd.DataFrame()
    completed["EMA21"] = completed["close"].ewm(span=21, adjust=False).mean()
    completed["EMA20"] = completed["close"].ewm(span=20, adjust=False).mean()
    completed["EMA50"] = completed["close"].ewm(span=50, adjust=False).mean()
    tr = pd.concat([
        completed["high"] - completed["low"],
        (completed["high"] - completed["close"].shift()).abs(),
        (completed["low"] - completed["close"].shift()).abs()
    ], axis=1).max(axis=1)
    completed["ATR14"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    current_daily = x[x.index >= monday]
    current_open = float(current_daily.iloc[0]["open"]) if not current_daily.empty else np.nan
    current_close = float(current_daily.iloc[-1]["close"]) if not current_daily.empty else np.nan
    current_date = current_daily.index[-1].date() if not current_daily.empty else None
    current = pd.DataFrame([{"Week Open": current_open, "Current Close": current_close, "Current Date": current_date}])
    return completed, current

def _signal_for_symbol(symbol, daily, entry_mode="Existing EMA21"):

    weekly, current = _weekly_bars(daily)
    if len(weekly) < 60:
        return None, {"Symbol": symbol, "Error": "Insufficient completed weekly history"}
    w = weekly.reset_index().rename(columns={"date": "Week"})
    i = len(w) - 1
    # Most recent completed week must be the confirmation candle; older signals are not fresh BUYs.
    setup = i - 1
    if setup < 1:
        return None, None
    reclaimed = (
        float(w.loc[setup, "close"]) > float(w.loc[setup, "EMA21"])
        and float(w.loc[setup - 1, "close"]) <= float(w.loc[setup - 1, "EMA21"])
    )
    confirmed = float(w.loc[i, "close"]) > float(w.loc[setup, "close"])
    if not (reclaimed and confirmed):
        return None, None

    # Optional research entry filter. Existing production rules remain the default.
    setup_close = float(w.loc[setup, "close"])
    ema21_now = float(w.loc[i, "EMA21"])
    ema21_four_weeks_ago = float(w.loc[i-4, "EMA21"]) if i >= 4 else np.nan
    prior_20w_volumes = (
        pd.to_numeric(w.loc[i-20:i-1, "volume"], errors="coerce").tolist()
        if i >= 20 else []
    )
    filter_metrics = quality_entry_metrics(
        ema21_now=ema21_now,
        ema21_four_weeks_ago=ema21_four_weeks_ago,
        candle_high=float(w.loc[i, "high"]),
        candle_low=float(w.loc[i, "low"]),
        confirmation_close=float(w.loc[i, "close"]),
        confirmation_volume=float(w.loc[i, "volume"]) if pd.notna(w.loc[i, "volume"]) else None,
        prior_20_week_volumes=prior_20w_volumes,
    )
    close_position = filter_metrics["close_position"]
    volume_ratio = filter_metrics["volume_ratio"]
    if entry_mode == "Research: EMA21 rising only" and not filter_metrics["ema_rising"]:
        return None, None
    if entry_mode == "Research: EMA21 + candle + volume" and not filter_metrics["passes"]:
        return None, None
    confirm_close = float(w.loc[i, "close"])
    ema21 = float(w.loc[i, "EMA21"])
    atr = float(w.loc[i, "ATR14"]) if pd.notna(w.loc[i, "ATR14"]) else np.nan
    week_open = float(current.iloc[0]["Week Open"])
    cmp = float(current.iloc[0]["Current Close"])
    recovery_atr = (setup_close - float(w.loc[setup, "EMA21"])) / atr if np.isfinite(atr) and atr > 0 else np.nan
    ema21_slope = (ema21 / float(w.loc[i-4, "EMA21"]) - 1) * 100 if i >= 4 and float(w.loc[i-4, "EMA21"]) > 0 else np.nan
    ret13 = (confirm_close / float(w.loc[i-13, "close"]) - 1) * 100 if i >= 13 else np.nan
    ret26 = (confirm_close / float(w.loc[i-26, "close"]) - 1) * 100 if i >= 26 else np.nan
    ext = (cmp / week_open - 1) * 100 if np.isfinite(week_open) and week_open > 0 and np.isfinite(cmp) else np.nan
    return {
        "Symbol": symbol, "Setup Week": pd.Timestamp(w.loc[setup, "Week"]).date(),
        "Confirmation Week": pd.Timestamp(w.loc[i, "Week"]).date(),
        "Confirmation Close": confirm_close, "Entry Week Open": week_open,
        "Current Price": cmp, "EMA21": ema21,
        "Recovery Strength (ATR)": recovery_atr,
        "Confirmation Strength %": (confirm_close / setup_close - 1) * 100,
        "EMA21 Slope 4W %": ema21_slope, "Confirmation Close Position %": close_position * 100 if np.isfinite(close_position) else np.nan,
        "Confirmation Volume / Prior 20W Avg": volume_ratio,
        "13W Return %": ret13, "26W Return %": ret26,
        "Entry Extension %": ext,
        "Entry Status": "BUY - NEXT WEEK OPEN" if np.isfinite(week_open) else "BUY SIGNAL - WAIT FOR NEXT WEEK OPEN",
    }, None

def _rank_signals(df):
    if df.empty:
        return df
    # Cross-sectional percentile ranks: every valid signal remains in the output.
    specs = [
        ("Recovery Strength (ATR)", True, 0.20),
        ("Confirmation Strength %", True, 0.20),
        ("EMA21 Slope 4W %", True, 0.20),
        ("Relative Strength Score", True, 0.20),
        ("Entry Extension %", False, 0.20),
    ]
    for col, ascending, weight in specs:
        vals = pd.to_numeric(df[col], errors="coerce")
        pct = vals.rank(pct=True, ascending=ascending).fillna(0.5) * 100
        df[col + " Rank"] = pct
    df["Rank Score"] = sum(df[col + " Rank"] * weight for col, _, weight in specs)
    return df.sort_values(["Rank Score", "Confirmation Strength %"], ascending=[False, False]).reset_index(drop=True)

def build_long_term_scan(daily_history, entry_mode="Existing EMA21", total_count=None, benchmark_label="Nifty 200"):
    """Build the existing weekly EMA21 scan from already-downloaded daily candles."""
    rows, errors, universe_returns = [], [], []
    for symbol, daily in daily_history.items():
        try:
            if daily is None or len(daily) < 300:
                raise ValueError("Insufficient daily history")
            completed_daily = _completed_daily(daily)
            if len(completed_daily) < 300:
                raise ValueError("Insufficient completed daily history")
            weekly_all, _current_all = _weekly_bars(completed_daily)
            if len(weekly_all) >= 27:
                c_all = weekly_all["close"]
                universe_returns.append({
                    "Symbol": symbol,
                    "13W Return %": (float(c_all.iloc[-1]) / float(c_all.iloc[-14]) - 1) * 100,
                    "26W Return %": (float(c_all.iloc[-1]) / float(c_all.iloc[-27]) - 1) * 100,
                })
            signal, error = _signal_for_symbol(symbol, completed_daily, entry_mode=entry_mode)
            if signal:
                rows.append(signal)
            if error:
                errors.append(error)
        except Exception as exc:
            errors.append({"Symbol": symbol, "Error": str(exc)})
    df = pd.DataFrame(rows)
    if not df.empty:
        universe_df = pd.DataFrame(universe_returns)
        for horizon in ["13W", "26W"]:
            col = horizon + " Return %"
            median = pd.to_numeric(universe_df[col], errors="coerce").median() if not universe_df.empty else 0.0
            df[horizon + f" Excess vs {benchmark_label} Median %"] = pd.to_numeric(df[col], errors="coerce") - median
        df["Relative Strength Score"] = (
            df[f"13W Excess vs {benchmark_label} Median %"].rank(pct=True).fillna(0.5) * 50
            + df[f"26W Excess vs {benchmark_label} Median %"].rank(pct=True).fillna(0.5) * 50
        )
        df = _rank_signals(df)
        df.insert(0, "Rank", np.arange(1, len(df) + 1))
    return df, pd.DataFrame(errors), int(total_count if total_count is not None else len(daily_history))
