"""Isolated exit-management research using unchanged short-term-tightening entries.

Research only. Current Nifty 500 constituents introduce survivorship bias.
Entries are next-session opens. OHLC ambiguity is handled conservatively:
an existing stop is checked before a same-day +2R target. Costs are deducted
once per completed position. No production scanner or order placement.
"""
import time
from pathlib import Path
from io import StringIO

import numpy as np
import pandas as pd
import requests

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from short_term_tightening import detect_short_term_tightening

HISTORY_DAYS = 1095
ROUND_TRIP_COST_PCT = 0.25
REQUEST_DELAY_SECONDS = 0.40
MAX_HOLD_SESSIONS = 40
OUTPUT = Path("exit_management_results")
NIFTY500_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"


def _validate_symbols(raw_symbols, source):
    symbols = sorted({
        str(symbol).strip().upper()
        for symbol in raw_symbols
        if symbol and str(symbol).strip()
    })
    # Fail closed: do not silently backtest a partial or wrong index.
    if not 450 <= len(symbols) <= 550:
        raise ValueError(
            f"{source} returned {len(symbols)} symbols; expected a Nifty 500-sized universe"
        )
    if "GREAVESCOT" not in symbols:
        symbols.append("GREAVESCOT")
    return symbols


def load_universe():
    errors = []
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,text/plain,*/*",
        "Referer": "https://www.niftyindices.com/",
    }

    # Primary source: official Nifty Indices constituents CSV.
    try:
        response = requests.get(NIFTY500_URL, headers=headers, timeout=30)
        response.raise_for_status()
        data = pd.read_csv(StringIO(response.text))
        col = next(
            (c for c in data.columns if str(c).strip().lower() == "symbol"),
            None,
        )
        if col is None:
            raise ValueError("Official Nifty 500 CSV has no Symbol column")
        symbols = _validate_symbols(data[col].dropna(), "Official Nifty 500 CSV")
        print(f"Nifty 500 loaded from official Nifty Indices CSV: {len(symbols)} including GREAVESCOT")
        return symbols
    except Exception as exc:
        errors.append(f"Official Nifty Indices CSV: {exc}")
        print(f"Official Nifty 500 source unavailable; trying fallback. {exc}", flush=True)

    # Fallback API republishes NSE index constituents and documents Nifty 500 support.
    try:
        response = requests.get(
            "https://api.dharun.dev/v1/indices/nifty-500",
            headers={"User-Agent": "TradeRadar-Research/1.0", "Accept": "application/json"},
            timeout=30,
        )
        response.raise_for_status()
        body = response.json()
        data = body.get("data", {})
        if data.get("id") != "nifty-500":
            raise ValueError(f"Unexpected index id: {data.get('id')!r}")
        members = data.get("members", [])
        symbols = _validate_symbols(
            [member.get("symbol") for member in members],
            "Fallback Nifty 500 API",
        )
        print(
            f"Nifty 500 loaded from fallback API: {len(symbols)} including GREAVESCOT; "
            f"source version={body.get('meta', {}).get('source', {}).get('version', 'unknown')}",
            flush=True,
        )
        return symbols
    except Exception as exc:
        errors.append(f"Fallback Nifty 500 API: {exc}")

    raise RuntimeError(
        "Unable to load a validated Nifty 500 universe from either source:\n"
        + "\n".join(errors)
    )

def indicators(df):
    high, low, close = df["high"], df["low"], df["close"]
    prev = close.shift(1)
    tr = pd.concat([high-low, (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    return tr.rolling(14).mean(), close.ewm(span=20, adjust=False).mean()


def clean_candles(candles):
    df = pd.DataFrame(candles).copy()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["open", "high", "low", "close", "volume"]).reset_index(drop=True)


def collect_entries(df, symbol):
    """Same detector, watch-to-breakout window, next-open entry and 5-bar signal lockout."""
    entries, watch_count, breakout_count = [], 0, 0
    last_entry_signal = -999
    for idx in range(69, len(df) - 42):
        if idx - last_entry_signal < 5:
            continue
        signal = detect_short_term_tightening(df.iloc[max(0, idx-119):idx+1])
        if not signal:
            continue
        if signal["Status"] == "STRONG WATCH - TIGHTENING":
            watch_count += 1
            found = None
            for future_idx in range(idx+1, min(idx+6, len(df)-42)):
                candidate = detect_short_term_tightening(df.iloc[max(0, future_idx-119):future_idx+1])
                if candidate and candidate["Status"] == "BUY CANDIDATE - BREAKOUT CONFIRMED":
                    found = (future_idx, candidate)
                    break
            if found is None:
                continue
            signal_idx, signal = found
        else:
            breakout_count += 1
            signal_idx = idx

        entry_idx = signal_idx + 1
        entry = float(df.iloc[entry_idx]["open"])
        atr_series, _ = indicators(df.iloc[:signal_idx+1])
        atr = float(atr_series.iloc[-1])
        structure_low = float(df.iloc[max(0, signal_idx-4):signal_idx+1]["low"].min())
        stop = structure_low - 0.5*atr
        if not (np.isfinite(entry) and entry > 0 and np.isfinite(stop) and 0 < stop < entry):
            continue
        entries.append({
            "Symbol": symbol, "Signal Date": str(df.iloc[signal_idx]["date"])[:10],
            "Entry Date": str(df.iloc[entry_idx]["date"])[:10],
            "Entry": entry, "Initial Stop": stop, "Initial Risk": entry-stop,
            "Risk %": (entry-stop)/entry*100, "Pivot": signal.get("Pivot"),
            "entry_idx": entry_idx,
        })
        last_entry_signal = signal_idx
    return entries, watch_count, breakout_count


def simulate_managed(df, trade, mode):
    entry_idx, entry, initial_stop = trade["entry_idx"], trade["Entry"], trade["Initial Stop"]
    risk = trade["Initial Risk"]
    target = entry + 2*risk
    half_done, half_exit = False, None
    remaining_exit, reason = None, None
    active_stop = initial_stop
    below_ema_count = 0
    atr_all, ema_all = indicators(df)
    end = min(len(df), entry_idx + MAX_HOLD_SESSIONS)
    used = df.iloc[entry_idx:end]
    if used.empty:
        return None
    for idx in range(entry_idx, end):
        candle = df.iloc[idx]
        op, hi, lo, cl = map(float, (candle["open"], candle["high"], candle["low"], candle["close"]))
        # Stop check precedes target check: conservative when both are touched intraday.
        if op <= active_stop:
            px = op
            if not half_done:
                remaining_exit, reason = px, "GAP_INITIAL_STOP"
            else:
                remaining_exit, reason = px, "GAP_TRAILING_STOP" if mode == "B" else "GAP_INITIAL_STOP"
            break
        if lo <= active_stop:
            px = active_stop
            if not half_done:
                remaining_exit, reason = px, "INITIAL_STOP"
            else:
                remaining_exit, reason = px, "TRAILING_STOP" if mode == "B" else "INITIAL_STOP"
            break

        if not half_done and hi >= target:
            half_done, half_exit = True, target

        if half_done and mode == "B":
            # Today's completed candle updates a stop that is active from next session.
            hist_start = max(0, idx-9)
            trail_low = float(df.iloc[hist_start:idx+1]["low"].min())
            atr = float(atr_all.iloc[idx]) if np.isfinite(atr_all.iloc[idx]) else 0.0
            candidate_stop = trail_low - 0.5*atr
            if candidate_stop > active_stop:
                active_stop = candidate_stop

        if half_done and mode == "C":
            ema = float(ema_all.iloc[idx]) if np.isfinite(ema_all.iloc[idx]) else np.nan
            below_ema_count = below_ema_count + 1 if np.isfinite(ema) and cl < ema else 0
            if below_ema_count >= 2:
                remaining_exit, reason = cl, "TWO_CLOSES_BELOW_EMA20"
                break

    if remaining_exit is None:
        remaining_exit = float(df.iloc[end-1]["close"])
        reason = "MAX_HOLD_40" if end == entry_idx+MAX_HOLD_SESSIONS else "DATA_END"
    if half_done:
        gross_return = (0.5*(half_exit/entry-1) + 0.5*(remaining_exit/entry-1))*100
    else:
        gross_return = (remaining_exit/entry-1)*100
    net_return = gross_return - ROUND_TRIP_COST_PCT
    # Measure excursions only until the actual exit, not the full 40-session
    # maximum holding window.
    held = df.iloc[entry_idx:idx+1]
    max_high = float(held["high"].max())
    max_low = float(held["low"].min())
    return {
        **{k:v for k,v in trade.items() if k != "entry_idx"},
        "Variant": mode, "Target +2R": round(target, 2), "Partial Booked": half_done,
        "Partial Exit": round(half_exit, 2) if half_done else None,
        "Final Exit": round(remaining_exit, 2), "Exit Reason": reason,
        "Holding Sessions": int(min(end-entry_idx, idx-entry_idx+1)),
        "MFE %": round((max_high/entry-1)*100, 2),
        "MAE %": round((max_low/entry-1)*100, 2),
        "Net Return %": round(net_return, 2),
    }


def simulate_baseline(df, trade, horizon):
    entry_idx, entry, stop = trade["entry_idx"], trade["Entry"], trade["Initial Stop"]
    future = df.iloc[entry_idx:entry_idx+horizon]
    if len(future) < horizon:
        return None
    exit_price, reason, used = float(future.iloc[-1]["close"]), "TIME", future
    for pos, (_, candle) in enumerate(future.iterrows()):
        op, lo = float(candle["open"]), float(candle["low"])
        if op <= stop:
            exit_price, reason, used = op, "GAP_STOP", future.iloc[:pos+1]
            break
        if lo <= stop:
            exit_price, reason, used = stop, "STOP", future.iloc[:pos+1]
            break
    return {
        **{k:v for k,v in trade.items() if k != "entry_idx"},
        "Variant": f"A_BASELINE_{horizon}D", "Partial Booked": False,
        "Final Exit": round(exit_price, 2), "Exit Reason": reason,
        "Holding Sessions": len(used),
        "MFE %": round((float(used["high"].max())/entry-1)*100, 2),
        "MAE %": round((float(used["low"].min())/entry-1)*100, 2),
        "Net Return %": round((exit_price/entry-1)*100-ROUND_TRIP_COST_PCT, 2),
    }


def summarize(results):
    rows = []
    for variant, group in results.groupby("Variant"):
        r = group["Net Return %"].astype(float)
        wins, losses = r[r > 0], r[r < 0]
        pf = wins.sum()/abs(losses.sum()) if len(losses) and losses.sum() else np.nan
        # Chronological equal-notional trade-return drawdown only.
        # This is NOT portfolio drawdown: positions overlap and concurrency/
        # capital allocation are not simulated in this research runner.
        ordered = group.assign(
            _entry_date=pd.to_datetime(group["Entry Date"], errors="coerce")
        ).sort_values(["_entry_date", "Signal Date", "Symbol"], kind="stable")
        cumulative = ordered["Net Return %"].astype(float).cumsum()
        drawdown = cumulative - cumulative.cummax()
        dd = float(drawdown.min()) if len(drawdown) else 0.0
        rows.append({
            "Variant": variant, "Trades": len(group),
            "Win Rate %": round((r > 0).mean()*100, 2),
            "Average Net Return %": round(r.mean(), 2),
            "Median Net Return %": round(r.median(), 2),
            "Profit Factor": round(pf, 2) if np.isfinite(pf) else None,
            "Max Drawdown (cumulative equal-notional trade returns, percentage points)": round(dd, 2),
            "Average Holding Sessions": round(group["Holding Sessions"].mean(), 2),
            "Average MFE %": round(group["MFE %"].mean(), 2),
            "Average MAE %": round(group["MAE %"].mean(), 2),
            "2R Partial Hit %": round(group["Partial Booked"].fillna(False).astype(bool).mean()*100, 2),
        })
    return pd.DataFrame(rows)


def main():
    OUTPUT.mkdir(exist_ok=True)
    kite, _ = connect_zerodha()
    if kite is None:
        raise RuntimeError("Zerodha connection failed; check configured repository secrets.")
    symbols = load_universe()
    print(f"Loaded {len(symbols)} current Nifty 500 symbols plus GREAVESCOT.")
    all_rows, diagnostics, failures = [], [], []
    for i, symbol in enumerate(symbols, 1):
        print(f"[{i}/{len(symbols)}] {symbol}", flush=True)
        try:
            token = get_instrument_token(kite, symbol)
            if token is None:
                failures.append({"Symbol":symbol, "Reason":"TOKEN_NOT_FOUND"})
                continue
            candles = get_historical_data(kite, token, interval="day", days=HISTORY_DAYS, symbol=symbol)
            df = clean_candles(candles)
            if len(df) < 90:
                diagnostics.append({"Symbol":symbol, "Candles":len(df), "Entries":0})
                continue
            entries, watches, breakouts = collect_entries(df, symbol)
            diagnostics.append({"Symbol":symbol, "Candles":len(df), "Watch Signals":watches,
                                "Direct Breakouts":breakouts, "Entries":len(entries)})
            for trade in entries:
                for horizon in (3, 5, 10):
                    row = simulate_baseline(df, trade, horizon)
                    if row: all_rows.append(row)
                for mode in ("B", "C"):
                    row = simulate_managed(df, trade, mode)
                    if row: all_rows.append(row)
        except Exception as exc:
            failures.append({"Symbol":symbol, "Reason":str(exc)[:250]})
        time.sleep(REQUEST_DELAY_SECONDS)

    trades = pd.DataFrame(all_rows)
    trades.to_csv(OUTPUT/"exit_comparison_trades.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUTPUT/"symbol_diagnostics.csv", index=False)
    pd.DataFrame(failures).to_csv(OUTPUT/"failed_symbols.csv", index=False)
    if not trades.empty:
        summary = summarize(trades)
        summary.to_csv(OUTPUT/"exit_comparison_summary.csv", index=False)
        print(summary.to_string(index=False))
    print(f"Finished. Trade records={len(trades)}; failures={len(failures)}")


if __name__ == "__main__":
    main()
