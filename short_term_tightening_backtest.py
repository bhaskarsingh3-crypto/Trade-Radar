"""Research-only forward test for short-term tightening.

Uses current Nifty 500 constituents plus GREAVESCOT. Current constituents create
survivorship bias; this is a screening study, not a point-in-time universe test.
Signals are evaluated only on data available at each close. Entries are next
session open. No production scanner imports or order placement.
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
HORIZONS = (3, 5, 10)
ROUND_TRIP_COST_PCT = 0.25
REQUEST_DELAY_SECONDS = 0.40
OUTPUT = Path("short_term_tightening_results")
NIFTY500_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"


def load_universe():
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/csv,text/plain,*/*",
        "Referer": "https://www.niftyindices.com/",
    }
    response = requests.get(NIFTY500_URL, headers=headers, timeout=30)
    response.raise_for_status()
    constituents = pd.read_csv(StringIO(response.text))
    col = next((c for c in constituents.columns if str(c).strip().lower() == "symbol"), None)
    if col is None:
        raise ValueError("Nifty 500 CSV has no Symbol column")
    symbols = sorted(set(constituents[col].dropna().astype(str).str.strip().str.upper()))
    if "GREAVESCOT" not in symbols:
        symbols.append("GREAVESCOT")
    return symbols


def _atr14(df):
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(14).mean()


def _evaluate_trade(df, signal_index, symbol, signal):
    entry_index = signal_index + 1
    if entry_index >= len(df):
        return []
    entry = float(df.iloc[entry_index]["open"])
    if not np.isfinite(entry) or entry <= 0:
        return []
    atr = float(_atr14(df.iloc[:signal_index + 1]).iloc[-1])
    structure_low = float(df.iloc[max(0, signal_index - 4):signal_index + 1]["low"].min())
    if not np.isfinite(atr) or atr <= 0:
        return []
    stop = structure_low - 0.5 * atr
    if stop <= 0 or stop >= entry:
        return []
    rows = []
    for horizon in HORIZONS:
        future = df.iloc[entry_index:entry_index + horizon]
        if len(future) < horizon:
            continue
        exit_price = float(future.iloc[-1]["close"])
        exit_reason = "TIME"
        used = future
        for pos, (_, candle) in enumerate(future.iterrows()):
            op, lo = float(candle["open"]), float(candle["low"])
            if op <= stop:
                exit_price, exit_reason = op, "GAP_STOP"
            elif lo <= stop:
                exit_price, exit_reason = stop, "STOP"
            else:
                continue
            used = future.iloc[:pos + 1]
            break
        net = ((exit_price / entry) - 1) * 100 - ROUND_TRIP_COST_PCT
        rows.append({
            "Symbol": symbol,
            "Signal Date": str(df.iloc[signal_index]["date"])[:10],
            "Signal Status": signal["Status"],
            "Entry Date": str(df.iloc[entry_index]["date"])[:10],
            "Entry": round(entry, 2),
            "Pivot": signal["Pivot"],
            "Stop": round(stop, 2),
            "Horizon": horizon,
            "Exit": round(exit_price, 2),
            "Exit Reason": exit_reason,
            "Net Return %": round(net, 2),
            "MFE %": round((float(used["high"].max()) / entry - 1) * 100, 2),
            "MAE %": round((float(used["low"].min()) / entry - 1) * 100, 2),
        })
    return rows


def backtest_symbol(symbol, candles):
    df = pd.DataFrame(candles).copy()
    if df.empty:
        return [], 0, 0
    # Kite data is normally chronological; enforce it and remove duplicate dates.
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "volume"]).reset_index(drop=True)
    if len(df) < 90:
        return [], 0, 0

    trades, watch_count, breakout_count = [], 0, 0
    last_entry_signal = -999
    for idx in range(69, len(df) - max(HORIZONS) - 1):
        if idx - last_entry_signal < 5:
            continue
        signal = detect_short_term_tightening(df.iloc[max(0, idx - 119):idx + 1])
        if not signal:
            continue
        if signal["Status"] == "STRONG WATCH - TIGHTENING":
            watch_count += 1
            # A watch is actionable only if a volume-confirmed breakout appears
            # within the next five completed sessions; entry follows that close.
            breakout_idx = None
            breakout_signal = None
            for future_idx in range(idx + 1, min(idx + 6, len(df) - max(HORIZONS) - 1)):
                future_signal = detect_short_term_tightening(df.iloc[max(0, future_idx - 119):future_idx + 1])
                if future_signal and future_signal["Status"] == "BUY CANDIDATE - BREAKOUT CONFIRMED":
                    breakout_idx, breakout_signal = future_idx, future_signal
                    break
            if breakout_idx is None:
                continue
            signal_index, signal = breakout_idx, breakout_signal
        else:
            breakout_count += 1
            signal_index = idx
        trades.extend(_evaluate_trade(df, signal_index, symbol, signal))
        last_entry_signal = signal_index
    return trades, watch_count, breakout_count


def main():
    OUTPUT.mkdir(exist_ok=True)
    kite, profile = connect_zerodha()
    if kite is None:
        raise RuntimeError("Zerodha connection failed; check configured repository secrets.")
    symbols = load_universe()
    print(f"Loaded {len(symbols)} symbols (current Nifty 500 plus GREAVESCOT).")
    all_trades, diagnostics, failures = [], [], []
    for i, symbol in enumerate(symbols, 1):
        print(f"[{i}/{len(symbols)}] {symbol}", flush=True)
        try:
            token = get_instrument_token(kite, symbol)
            if token is None:
                failures.append({"Symbol": symbol, "Reason": "TOKEN_NOT_FOUND"})
                continue
            candles = get_historical_data(kite, token, interval="day", days=HISTORY_DAYS, symbol=symbol)
            trades, watches, breakouts = backtest_symbol(symbol, candles)
            all_trades.extend(trades)
            diagnostics.append({"Symbol": symbol, "Candles": len(candles), "Watch Signals": watches, "Breakout Signals": breakouts, "Trade Records": len(trades)})
        except Exception as exc:
            failures.append({"Symbol": symbol, "Reason": str(exc)[:250]})
        time.sleep(REQUEST_DELAY_SECONDS)

    pd.DataFrame(diagnostics).to_csv(OUTPUT / "symbol_diagnostics.csv", index=False)
    pd.DataFrame(failures).to_csv(OUTPUT / "failed_symbols.csv", index=False)
    trades = pd.DataFrame(all_trades)
    trades.to_csv(OUTPUT / "trades.csv", index=False)
    if not trades.empty:
        summary = []
        for (status, horizon), group in trades.groupby(["Signal Status", "Horizon"]):
            returns = group["Net Return %"]
            wins, losses = returns[returns > 0], returns[returns < 0]
            pf = wins.sum() / abs(losses.sum()) if len(losses) and abs(losses.sum()) else np.nan
            summary.append({
                "Signal Status": status, "Horizon": int(horizon), "Trades": len(group),
                "Win Rate %": round((returns > 0).mean() * 100, 2),
                "Average Net Return %": round(returns.mean(), 2),
                "Profit Factor": round(pf, 2) if np.isfinite(pf) else None,
                "Median Net Return %": round(returns.median(), 2),
                "Average MFE %": round(group["MFE %"].mean(), 2),
                "Average MAE %": round(group["MAE %"].mean(), 2),
            })
        pd.DataFrame(summary).to_csv(OUTPUT / "performance_summary.csv", index=False)
        print(pd.DataFrame(summary).to_string(index=False))
    print(f"Completed. Trades={len(trades)}; failures={len(failures)}; output={OUTPUT}")


if __name__ == "__main__":
    main()
