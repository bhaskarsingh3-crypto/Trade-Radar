"""Research-only event study for independent 2–8 week swing setups.

This is deliberately separate from every deployed app. It uses completed daily
candles and next-session-open entries. Results are event studies, not a portfolio
backtest; overlapping observations are disclosed in the methodology.
"""
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks

OUT = Path("swing_edge_results")
HISTORY_DAYS = 1900
REQUEST_DELAY = 0.40
COST_PCT = 0.30
MIN_HISTORY = 260
SPECIAL_SYMBOLS = ("BSE",)


def prepare(candles):
    d = pd.DataFrame(candles)
    required = ["date", "open", "high", "low", "close", "volume"]
    if d.empty or any(c not in d for c in required):
        return pd.DataFrame()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    if d["date"].dt.tz is not None:
        d["date"] = d["date"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    for c in required[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=required).sort_values("date").drop_duplicates("date").reset_index(drop=True)
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    if now.strftime("%H:%M") < "15:45":
        d = d[d.date.dt.normalize() < pd.Timestamp(now.date())].reset_index(drop=True)
    d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1) & (d.volume >= 0)].reset_index(drop=True)
    if len(d) < MIN_HISTORY:
        return pd.DataFrame()
    c, p = d.close, d.close.shift(1)
    tr = pd.concat([(d.high-d.low), (d.high-p).abs(), (d.low-p).abs()], axis=1).max(axis=1)
    d["ema20"] = c.ewm(span=20, adjust=False).mean()
    d["sma20"] = c.rolling(20).mean()
    d["sma50"] = c.rolling(50).mean()
    d["sma200"] = c.rolling(200).mean()
    d["atr14"] = tr.rolling(14).mean()
    d["vol20"] = d.volume.shift(1).rolling(20).mean()
    d["high20"] = d.high.shift(1).rolling(20).max()
    d["high55"] = d.high.shift(1).rolling(55).max()
    d["range10"] = d.high.rolling(10).max() / d.low.rolling(10).min() - 1
    d["range20"] = d.high.rolling(20).max() / d.low.rolling(20).min() - 1
    d["ret63"] = c / c.shift(63) - 1
    d["ret126"] = c / c.shift(126) - 1
    d["trend"] = (c > d.sma50) & (d.sma50 > d.sma200) & (d.sma50 > d.sma50.shift(20))
    # Engulfing uses real bodies; prior candle bearish, current bullish, body engulfs.
    prev_o, prev_c = d.open.shift(1), d.close.shift(1)
    d["engulf"] = (prev_c < prev_o) & (d.close > d.open) & (d.open <= prev_c) & (d.close >= prev_o)
    d["relvol"] = d.volume / d.vol20.replace(0, np.nan)
    d["close_pos"] = (d.close - d.low) / (d.high - d.low).replace(0, np.nan)
    d["tightening"] = d.range10 < d.range20.shift(10)
    return d


def add_cross_sectional_features(data):
    rows = []
    for symbol, d in data.items():
        part = d[["date", "ret63", "ret126"]].copy()
        part["symbol"] = symbol
        rows.append(part)
    if not rows:
        return {}
    panel = pd.concat(rows, ignore_index=True)
    panel["rs63_rank"] = panel.groupby("date")["ret63"].rank(pct=True)
    panel["rs126_rank"] = panel.groupby("date")["ret126"].rank(pct=True)
    panel["rs_rank"] = (panel.rs63_rank + panel.rs126_rank) / 2
    ranks = {}
    for symbol, g in panel.groupby("symbol"):
        ranks[symbol] = g.set_index("date")["rs_rank"]
    return ranks


def make_signals(data, ranks):
    events = []
    for symbol, d in data.items():
        rs = ranks.get(symbol, pd.Series(dtype=float))
        for i in range(MIN_HISTORY, len(d) - 1):
            r = d.iloc[i]
            rank = rs.get(r.date, np.nan)
            trend = bool(r.trend)
            # A: bullish engulfing + relative volume, no hidden look-ahead.
            engulf = bool(r.engulf and r.relvol >= 1.5 and r.close_pos >= 0.65)
            # B: early leadership without requiring today's breakout.
            early = bool(
                np.isfinite(rank) and rank >= 0.80 and r.ret63 > 0 and r.ret126 > 0
                and r.close > r.sma50 and r.sma50 > r.sma200
                and r.tightening and (r.high20 - r.close) / r.close <= 0.08
            )
            # C: ignition event. Alert only; entry is still next open and labelled.
            ignition = bool(
                r.relvol >= 2.0 and (r.high-r.low) / r.close >= 0.04
                and r.close_pos >= 0.75 and np.isfinite(rank) and rank >= 0.70
            )
            breakout = bool(
                r.close > r.high20 and r.relvol >= 1.5 and trend
                and np.isfinite(rank) and rank >= 0.70
            )
            combined = bool(early and (engulf or breakout))
            flags = {
                "ENGULF_VOL": engulf,
                "EARLY_MOMENTUM": early,
                "IGNITION_ALERT": ignition,
                "BREAKOUT_VOL": breakout,
                "EARLY_PLUS_ENTRY": combined,
                "ENGULF_TREND": engulf and trend,
            }
            for method, hit in flags.items():
                if hit:
                    events.append({
                        "Symbol": symbol, "Signal Date": r.date, "Method": method,
                        "Close": float(r.close), "Relative Volume": float(r.relvol),
                        "RS Percentile": float(rank) if np.isfinite(rank) else np.nan,
                        "Trend Confirmed": trend, "Signal Return 63D %": float(r.ret63*100),
                        "Signal Return 126D %": float(r.ret126*100),
                    })
    return pd.DataFrame(events)


def evaluate_events(events, data):
    rows = []
    for e in events.to_dict("records"):
        d = data[e["Symbol"]]
        matches = d.index[d.date == pd.Timestamp(e["Signal Date"])]
        if len(matches) == 0:
            continue
        i = int(matches[0])
        en = i + 1
        if en >= len(d):
            continue
        entry = float(d.iloc[en].open)
        if not np.isfinite(entry) or entry <= 0:
            continue
        for horizon in (10, 20, 40):
            end = en + horizon - 1
            if end >= len(d):
                continue
            future = d.iloc[en:end+1]
            exit_close = float(future.iloc[-1].close)
            net = (exit_close / entry - 1) * 100 - COST_PCT
            rows.append({**e, "Horizon Sessions": horizon, "Entry Date": d.iloc[en].date,
                "Entry Price": entry, "Exit Date": future.iloc[-1].date,
                "Net Return %": net,
                "MFE %": (float(future.high.max()) / entry - 1) * 100,
                "MAE %": (float(future.low.min()) / entry - 1) * 100})
    return pd.DataFrame(rows)


def summarize(outcomes):
    if outcomes.empty:
        return pd.DataFrame()
    rows = []
    for (method, horizon), g in outcomes.groupby(["Method", "Horizon Sessions"]):
        r = g["Net Return %"]
        gains, losses = r[r > 0], r[r < 0]
        rows.append({
            "Method": method, "Horizon Sessions": horizon, "Signals": len(g),
            "Win Rate %": round((r > 0).mean()*100, 2),
            "Average Net %": round(r.mean(), 3), "Median Net %": round(r.median(), 3),
            "Profit Factor": round(gains.sum()/abs(losses.sum()), 3) if len(losses) else np.inf,
            "Avg MFE %": round(g["MFE %"].mean(), 2), "Avg MAE %": round(g["MAE %"].mean(), 2),
        })
    return pd.DataFrame(rows).sort_values(["Horizon Sessions", "Method"])


def main():
    OUT.mkdir(exist_ok=True)
    kite, _ = connect_zerodha()
    if kite is None:
        raise RuntimeError("Zerodha connection failed. Check GitHub Actions secrets.")
    symbols = list(dict.fromkeys(get_nifty200_stocks() + list(SPECIAL_SYMBOLS)))
    data, errors = {}, []
    for n, symbol in enumerate(symbols, 1):
        try:
            token = get_instrument_token(kite, symbol)
            raw = get_historical_data(kite, token, interval="day", days=HISTORY_DAYS, symbol=symbol) if token else []
            d = prepare(raw)
            if d.empty:
                errors.append({"Symbol": symbol, "Error": "No token or insufficient valid daily history"})
            else:
                d["Symbol"] = symbol
                data[symbol] = d
        except Exception as exc:
            errors.append({"Symbol": symbol, "Error": str(exc)})
        print(f"Fetched {n}/{len(symbols)}: {symbol}", flush=True)
        if n < len(symbols):
            time.sleep(REQUEST_DELAY)
    if not data:
        raise RuntimeError("No usable historical data was downloaded.")
    # Preserve completed daily OHLCV and indicators for bar-by-bar execution tests.
    daily_bars = pd.concat(data.values(), ignore_index=True)
    daily_bars.to_csv(OUT/"daily_bars.csv", index=False)
    ranks = add_cross_sectional_features(data)
    events = make_signals(data, ranks)
    outcomes = evaluate_events(events, data) if not events.empty else pd.DataFrame()
    summary = summarize(outcomes)
    events.to_csv(OUT/"signals.csv", index=False)
    outcomes.to_csv(OUT/"event_outcomes.csv", index=False)
    summary.to_csv(OUT/"summary.csv", index=False)
    pd.DataFrame(errors).to_csv(OUT/"data_errors.csv", index=False)
    (OUT/"methodology.txt").write_text(
        "Research-only event study. Current Nifty 200 constituents plus BSE; this is not historical constituent reconstruction and is survivorship biased. "
        "Cross-sectional RS percentile is calculated from the available current-universe stocks on each date. "
        "Signals use completed daily candles; entry is next session open. "
        "ENGULF_VOL: real-body bullish engulfing, relative volume >=1.5x prior 20-session mean, close in upper 35% of range. "
        "EARLY_MOMENTUM: RS percentile >=80, positive 63/126-session returns, close above SMA50>SMA200, tightening 10-session range and within 8% of prior 20-session high. "
        "IGNITION_ALERT: relative volume >=2x, daily range >=4% of close, close in upper 25% of range, RS percentile >=70; alert only. "
        "BREAKOUT_VOL: close above prior 20-session high, relative volume >=1.5x, trend confirmed and RS percentile >=70. "
        "EARLY_PLUS_ENTRY: early momentum plus engulfing or breakout. ENGULF_TREND: engulfing with trend. "
        "Outcome horizons 10/20/40 sessions, next-open entry, horizon-end close exit, 0.30% estimated round-trip cost. "
        "MFE/MAE are high/low excursions during holding window. Outcomes overlap and are not independent; this is not a concurrent portfolio simulation. "
        "No slippage stress test, corporate action adjustment audit, taxes, liquidity constraints or historical constituent reconstruction yet. "
        "These are preliminary event-study results, not evidence of a deployable edge.\n", encoding="utf-8")
    print("\n=== EVENT STUDY SUMMARY ===")
    print(summary.to_string(index=False) if not summary.empty else "No qualifying signals")
    print(f"Usable symbols: {len(data)} / {len(symbols)}; errors: {len(errors)}")
    print(f"Signals: {len(events)}; outcome rows: {len(outcomes)}")
    print(f"Results directory: {OUT.resolve()}")


if __name__ == "__main__":
    main()
