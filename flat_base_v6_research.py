"""Flat Base V6 research-only validation. Does not modify the live scanner or V5 files."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks
from flat_base_quality_engine import prepare_quality_weekly_data, MIN_DAILY_HISTORY
from flat_base_backtest_v2 import prepare_stock_data, get_cached_daily_signal
from flat_base_ranking import add_flat_base_scores, classify_setup

WIDTH_LIMITS = (15, 20, 25, 35)
HORIZONS = (5, 10, 20, 40)
ROUND_TRIP_COST_PCT = 0.25
OUTPUT = Path("flat_base_v6_results")


def _simulate(symbol, row, daily, signal_index, horizon):
    entry_index = signal_index + 1
    if entry_index >= len(daily):
        return None
    segment = daily.iloc[signal_index]["_segment_id"]
    entry = daily.iloc[entry_index]
    if entry["_segment_id"] != segment or bool(entry.get("_data_gap_before", False)):
        return None
    entry_price = float(entry["Open"])
    stop = float(row["Stop Loss"])
    t1 = float(row["T1 Target"])
    t2 = float(row["T2 Target"])
    if not all(np.isfinite(x) and x > 0 for x in (entry_price, stop, t1, t2)):
        return None
    if entry_price <= stop or t1 <= entry_price:
        return None
    risk = entry_price - stop
    if (t1 - entry_price) / risk < 2.0:
        return None

    last_index = min(entry_index + horizon - 1, len(daily) - 1)
    exit_price = None
    reason = None
    exit_index = None
    t1_hit = False
    t2_hit = False
    for i in range(entry_index, last_index + 1):
        candle = daily.iloc[i]
        if candle["_segment_id"] != segment:
            return None
        if i > entry_index and bool(candle.get("_data_gap_before", False)):
            return None
        op, low, high = float(candle["Open"]), float(candle["Low"]), float(candle["High"])
        if not all(np.isfinite(x) and x > 0 for x in (op, low, high)):
            return None
        # Conservative OHLC rule: if stop and a target are both touched,
        # assume stop happened first because daily candles cannot show sequence.
        if op <= stop:
            exit_price, reason, exit_index = op, "STOP_GAP", i
            break
        if low <= stop:
            exit_price, reason, exit_index = stop, "STOP", i
            break
        if high >= t1:
            t1_hit = True
        if high >= t2:
            t2_hit = True
            exit_price, reason, exit_index = t2, "T2", i
            break
        if high >= t1:
            exit_price, reason, exit_index = t1, "T1", i
            break
    if exit_price is None:
        exit_price = float(daily.iloc[last_index]["Close"])
        reason, exit_index = "TIME_EXIT", last_index
    if not np.isfinite(exit_price) or exit_price <= 0:
        return None
    gross = (exit_price / entry_price - 1) * 100
    net = gross - ROUND_TRIP_COST_PCT
    return {
        "Symbol": symbol, "Signal Date": row["Signal Date"],
        "Entry Date": entry["Date"], "Exit Date": daily.iloc[exit_index]["Date"],
        "Signal Category": row["Action"], "Base Category": row["Base Category"],
        "Base Width %": float(row["Base Width %"]), "Width Limit %": row["Width Limit %"],
        "Base Duration Weeks": int(row["Base Duration Weeks"]),
        "Setup Score": float(row["Setup Score"]), "Holding Horizon": horizon,
        "Entry Price": entry_price, "Stop Loss": stop, "T1 Target": t1, "T2 Target": t2,
        "Exit Price": exit_price, "Exit Reason": reason, "T1 Hit": t1_hit,
        "T2 Hit": t2_hit, "Net Return %": net,
        "Net R": (exit_price - entry_price) / risk - ROUND_TRIP_COST_PCT / (risk / entry_price)
    }


def _summarize(trades):
    if trades.empty:
        return pd.DataFrame()
    rows = []
    keys = ["Width Limit %", "Signal Category", "Base Category", "Holding Horizon"]
    for key, g in trades.groupby(keys, dropna=False):
        r = g["Net Return %"].astype(float)
        wins, losses = r[r > 0], r[r < 0]
        gp, gl = wins.sum(), abs(losses.sum())
        # Equal-weight sequential trade curve; explicitly not a concurrent portfolio curve.
        curve = (1 + r / 100).cumprod()
        dd = (curve / curve.cummax() - 1).min() * 100
        rows.append(dict(zip(keys, key), Trades=len(g), Win_Rate_Pct=round((r > 0).mean()*100, 2),
            Avg_Net_Return_Pct=round(r.mean(), 3), Median_Net_Return_Pct=round(r.median(), 3),
            Profit_Factor=round(gp/gl, 3) if gl else (float("inf") if gp else 0),
            Avg_Net_R=round(g["Net R"].mean(), 3), T1_Hit_Rate_Pct=round(g["T1 Hit"].mean()*100, 2),
            T2_Hit_Rate_Pct=round(g["T2 Hit"].mean()*100, 2),
            Stop_Hit_Rate_Pct=round(g["Exit Reason"].isin(["STOP", "STOP_GAP"]).mean()*100, 2),
            Sequential_Trade_Drawdown_Pct=round(dd, 3)))
    return pd.DataFrame(rows)


def run_v6_research(stock_data):
    prepared, weekly_cache, weekly_dates = {}, {}, {}
    failures = []
    for symbol, raw in stock_data.items():
        try:
            daily = prepare_stock_data(raw)
            if daily is None:
                continue
            weekly = prepare_quality_weekly_data(daily)
            if weekly is None or weekly.empty:
                continue
            prepared[symbol], weekly_cache[symbol] = daily, weekly
            weekly_dates[symbol] = weekly["Date"].to_numpy(dtype="datetime64[ns]")
        except Exception as exc:
            failures.append({"Symbol": symbol, "Error": str(exc)})
    if not prepared:
        raise RuntimeError("No stocks had sufficient valid daily and weekly history.")

    # Build all eligible historical signal dates; preserve V5's continuous-segment logic.
    events = {}
    for symbol, daily in prepared.items():
        for seg in daily["_segment_id"].drop_duplicates():
            idxs = daily.index[daily["_segment_id"] == seg].tolist()
            if len(idxs) < MIN_DAILY_HISTORY:
                continue
            for idx in idxs[MIN_DAILY_HISTORY - 1:]:
                dt = pd.Timestamp(daily.iloc[idx]["Date"])
                events.setdefault(dt, []).append((symbol, idx))

    trades = []
    # Each width/category/horizon has its own no-overlap guard.
    last_exit = {}
    for date, items in sorted(events.items()):
        observations = []
        for symbol, idx in items:
            try:
                obs = get_cached_daily_signal(symbol, prepared[symbol], weekly_cache[symbol],
                                              weekly_dates[symbol], idx)
                if not obs.empty:
                    observations.append(obs)
            except Exception as exc:
                failures.append({"Symbol": symbol, "Date": str(date), "Error": str(exc)})
        if not observations:
            continue
        raw_signals = pd.concat(observations, ignore_index=True)
        scored = add_flat_base_scores(raw_signals)
        if scored.empty:
            continue
        for width in WIDTH_LIMITS:
            subset = scored[pd.to_numeric(scored["Base Width %"], errors="coerce") <= width].copy()
            if subset.empty:
                continue
            classified = subset.apply(classify_setup, axis=1)
            subset["Action"] = classified.apply(lambda x: x[0])
            subset["Action Reason"] = classified.apply(lambda x: x[1])
            subset = subset[subset["Action"].isin(["BUY", "STRONG WATCH"])].copy()
            if subset.empty:
                continue
            subset["Base Category"] = np.where(
                subset["Base Duration Weeks"].between(20, 39), "SWING",
                np.where(subset["Base Duration Weeks"].between(40, 100), "POSITIONAL", "OTHER"))
            subset = subset[subset["Base Category"].isin(["SWING", "POSITIONAL"])]
            # No top-5/top-10 ranking cap: retain best qualifying base per stock/category.
            subset = subset.sort_values(["Setup Score", "Base Width %"],
                                        ascending=[False, True]).drop_duplicates(
                                            ["Symbol", "Base Category"], keep="first")
            for _, signal in subset.iterrows():
                symbol = signal["Symbol"]
                match = prepared[symbol].index[prepared[symbol]["Date"] == date]
                if len(match) == 0:
                    continue
                sig_idx = int(match[-1])
                signal_dict = signal.to_dict()
                signal_dict["Width Limit %"] = width
                for horizon in HORIZONS:
                    key = (width, signal["Action"], signal["Base Category"], horizon, symbol)
                    prev = last_exit.get(key)
                    if prev is not None and date <= prev:
                        continue
                    trade = _simulate(symbol, signal_dict, prepared[symbol], sig_idx, horizon)
                    if trade is not None:
                        trades.append(trade)
                        last_exit[key] = pd.Timestamp(trade["Exit Date"])

    trade_df = pd.DataFrame(trades)
    summary = _summarize(trade_df)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    trade_df.to_csv(OUTPUT / "v6_trades.csv", index=False)
    summary.to_csv(OUTPUT / "v6_summary.csv", index=False)
    pd.DataFrame(failures).to_csv(OUTPUT / "v6_failures.csv", index=False)
    pd.DataFrame({"Symbol": list(prepared)}).to_csv(OUTPUT / "v6_stocks_prepared.csv", index=False)
    return trade_df, summary, pd.DataFrame(failures)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    symbols = get_nifty200_stocks()
    if len(symbols) < 180:
        raise RuntimeError(f"Incomplete Nifty 200 universe: {len(symbols)}")
    kite, _ = connect_zerodha()
    if kite is None:
        raise RuntimeError("Zerodha connection failed.")
    stock_data, failures = {}, []
    for i, symbol in enumerate(symbols, 1):
        try:
            token = get_instrument_token(kite, symbol)
            if token is None:
                failures.append({"Symbol": symbol, "Error": "Instrument token not found"})
                continue
            candles = get_historical_data(kite, token, interval="day", days=1825)
            frame = pd.DataFrame(candles)
            if not frame.empty:
                stock_data[symbol] = frame
            else:
                failures.append({"Symbol": symbol, "Error": "No historical candles"})
        except Exception as exc:
            failures.append({"Symbol": symbol, "Error": str(exc)})
        finally:
            time.sleep(0.40)
        print(f"[{i}/{len(symbols)}] {symbol}: {len(stock_data)} stocks downloaded")
    if len(stock_data) < 150:
        raise RuntimeError(f"Only {len(stock_data)} stocks downloaded; minimum 150 required.")
    trades, summary, sim_failures = run_v6_research(stock_data)
    if not sim_failures.empty:
        failures.extend(sim_failures.to_dict("records"))
    pd.DataFrame(failures).to_csv(OUTPUT / "download_and_run_failures.csv", index=False)
    print("V6 complete. Prepared:", len(stock_data), "Trades:", len(trades))
    print(summary.to_string(index=False) if not summary.empty else "No qualifying trades.")


if __name__ == "__main__":
    main()
