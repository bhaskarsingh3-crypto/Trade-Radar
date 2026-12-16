from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd

INPUT_DIR = Path("historical_data_audit_results")
OUTPUT_DIR = Path("multi_year_breakout_results/v2")
EXPECTED_STOCKS = 200
LOOKBACKS = {"2Y": 504, "3Y": 756, "4Y": 1008}
BUFFERS = [0.00, 0.01]
VOLUME_THRESHOLDS = [1.5, 2.0]
ATR_PERIOD = 14
INITIAL_STOP_ATR = 2.0
MAX_HOLDING = 250
ROUND_TRIP_COST_PCT = 0.10
PARTIAL_TARGET_PCT = 10.0

def prepare(raw):
    cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in cols if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    d = raw[cols].copy()
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
    for c in cols[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna().sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    d = d[(d.Open > 0) & (d.High >= d[["Open", "Close", "Low"]].max(axis=1)) &
          (d.Low <= d[["Open", "Close", "High"]].min(axis=1)) & (d.Volume >= 0)].reset_index(drop=True)
    if len(d) < 1100:
        raise ValueError(f"Insufficient usable history: {len(d)} rows")
    d["EMA50"] = d.Close.ewm(span=50, adjust=False).mean()
    pc = d.Close.shift(1)
    tr = pd.concat([d.High-d.Low, (d.High-pc).abs(), (d.Low-pc).abs()], axis=1).max(axis=1)
    d["ATR14"] = tr.ewm(alpha=1/ATR_PERIOD, adjust=False).mean()
    d["VolAvg20"] = d.Volume.shift(1).rolling(20).mean()
    d["VolRatio"] = d.Volume / d.VolAvg20.replace(0, np.nan)
    for label, n in LOOKBACKS.items():
        d[f"PriorHigh_{label}"] = d.High.shift(1).rolling(n, min_periods=n).max()
    return d

def profit_factor(values):
    wins = values[values > 0].sum()
    losses = abs(values[values < 0].sum())
    return round(float(wins / losses), 3) if losses > 0 else np.nan

def simulate(d, symbol, i, lookback_label, lookback_n, buffer_pct, volume_min, exit_method):
    entry_i = i + 1
    if entry_i >= len(d):
        return None
    signal = d.iloc[i]
    entry_bar = d.iloc[entry_i]
    entry = float(entry_bar.Open)
    atr = float(signal.ATR14)
    stop = entry - INITIAL_STOP_ATR * atr
    if entry <= 0 or atr <= 0 or stop <= 0:
        return None

    target = entry * (1 + PARTIAL_TARGET_PCT / 100)
    end_i = min(entry_i + MAX_HOLDING - 1, len(d) - 1)
    highest = entry
    lowest = entry
    partial_done = False
    partial_fill = np.nan
    runner_exit = np.nan
    exit_reason = None
    exit_i = end_i

    for j in range(entry_i, end_i + 1):
        bar = d.iloc[j]
        op, hi, lo, cl = map(float, (bar.Open, bar.High, bar.Low, bar.Close))
        highest = max(highest, hi)
        lowest = min(lowest, lo)

        # Conservative daily-bar ordering: if stop and target are both touched,
        # assume the stop happened first. A gap through the stop fills at open.
        if op <= stop:
            runner_exit = op
            exit_reason = "STOP_GAP"
            exit_i = j
            break
        if lo <= stop:
            runner_exit = stop
            exit_reason = "STOP"
            exit_i = j
            break

        if exit_method == "50pct_at_10pct_then_ema50" and not partial_done:
            if op >= target:
                partial_fill = op
                partial_done = True
            elif hi >= target:
                partial_fill = target
                partial_done = True

        if cl < float(bar.EMA50):
            runner_exit = cl
            exit_reason = "EMA50_EXIT"
            exit_i = j
            break

    if not exit_reason:
        runner_exit = float(d.iloc[end_i].Close)
        exit_reason = "HORIZON_EXIT"

    if exit_method == "ema50_full_exit":
        gross_pct = (runner_exit / entry - 1) * 100
        exit_date = d.iloc[exit_i].Date
        partial_weight = 0.0
    else:
        if partial_done:
            gross_pct = 0.5 * ((partial_fill / entry - 1) * 100) + 0.5 * ((runner_exit / entry - 1) * 100)
            partial_weight = 0.5
        else:
            gross_pct = (runner_exit / entry - 1) * 100
            partial_weight = 0.0
        exit_date = d.iloc[exit_i].Date

    # Approximate round-trip costs on the full position, including both legs
    # of the partial-exit method. Cost assumption is explicitly stated in output.
    net_pct = gross_pct - ROUND_TRIP_COST_PCT
    risk_pct = (entry - stop) / entry * 100
    return {
        "Symbol": symbol, "Lookback": lookback_label, "Lookback Sessions": lookback_n,
        "Breakout Buffer Pct": buffer_pct * 100, "Volume Threshold": volume_min,
        "Exit Method": exit_method, "Signal Date": signal.Date, "Entry Date": entry_bar.Date,
        "Exit Date": exit_date, "Entry": round(entry, 2), "Initial Stop": round(stop, 2),
        "Partial Target": round(target, 2), "Partial Filled": partial_done,
        "Partial Fill Price": round(float(partial_fill), 2) if partial_done else np.nan,
        "Runner Exit": round(float(runner_exit), 2), "Exit Reason": exit_reason,
        "Holding Sessions": exit_i - entry_i + 1, "Volume Ratio": round(float(signal.VolRatio), 2),
        "Gross Return Pct": round(gross_pct, 3), "Net Return Pct": round(net_pct, 3),
        "Net R": round(net_pct / risk_pct, 3) if risk_pct > 0 else np.nan,
        "MFE Pct": round((highest / entry - 1) * 100, 3),
        "MAE Pct": round((lowest / entry - 1) * 100, 3),
        "Partial Weight": partial_weight
    }

def summarize(trades):
    if trades.empty:
        return pd.DataFrame()
    keys = ["Lookback", "Lookback Sessions", "Breakout Buffer Pct", "Volume Threshold", "Exit Method"]
    rows = []
    for key, group in trades.groupby(keys, dropna=False):
        r = group["Net Return Pct"]
        rows.append({
            **dict(zip(keys, key)), "Trades": len(group),
            "Win Rate Pct": round((r > 0).mean() * 100, 2),
            "Average Net Return Pct": round(r.mean(), 3),
            "Median Net Return Pct": round(r.median(), 3),
            "Profit Factor": profit_factor(r),
            "Average MFE Pct": round(group["MFE Pct"].mean(), 3),
            "Average MAE Pct": round(group["MAE Pct"].mean(), 3),
            "Average Holding Sessions": round(group["Holding Sessions"].mean(), 1),
            "Partial Fill Rate Pct": round(group["Partial Filled"].mean() * 100, 2)
        })
    return pd.DataFrame(rows).sort_values(
        ["Exit Method", "Profit Factor", "Average Net Return Pct"],
        ascending=[True, False, False]
    )

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(INPUT_DIR.rglob("*_daily_history.csv"))
    symbols = [p.name.replace("_daily_history.csv", "").upper() for p in files]
    if len(files) != EXPECTED_STOCKS or len(set(symbols)) != EXPECTED_STOCKS:
        raise RuntimeError(
            f"Expected 200 unique daily files; found {len(files)} files / "
            f"{len(set(symbols))} symbols. Refresh historical audit."
        )

    trades, quality, errors = [], [], []
    for k, path in enumerate(files, 1):
        symbol = path.name.replace("_daily_history.csv", "").upper()
        try:
            data = prepare(pd.read_csv(path))
            start_count = len(trades)
            for label, lookback_n in LOOKBACKS.items():
                for buffer_pct in BUFFERS:
                    for volume_min in VOLUME_THRESHOLDS:
                        # Each exit method has its own non-overlapping trade stream.
                        for exit_method in ["ema50_full_exit", "50pct_at_10pct_then_ema50"]:
                            next_allowed = 0
                            for i in range(len(data) - 1):
                                level = data.iloc[i][f"PriorHigh_{label}"]
                                row = data.iloc[i]
                                if i < next_allowed or pd.isna(level) or pd.isna(row.VolRatio) or pd.isna(row.ATR14):
                                    continue
                                if row.Close <= level * (1 + buffer_pct) or row.VolRatio < volume_min:
                                    continue
                                trade = simulate(
                                    data, symbol, i, label, lookback_n,
                                    buffer_pct, volume_min, exit_method
                                )
                                if trade is not None:
                                    trades.append(trade)
                                    matched = data.index[data.Date == trade["Exit Date"]]
                                    if len(matched):
                                        next_allowed = int(matched[0]) + 1

            quality.append({
                "Symbol": symbol, "Status": "PASS", "Candles": len(data),
                "Trade Records": len(trades) - start_count,
                "First Date": data.Date.min(), "Last Date": data.Date.max(), "Error": ""
            })
            print(f"[{k}/200] {symbol}: {len(trades)-start_count} trade records", flush=True)
        except Exception as exc:
            errors.append({"Symbol": symbol, "Error": str(exc)})
            quality.append({
                "Symbol": symbol, "Status": "FAIL", "Candles": 0,
                "Trade Records": 0, "Error": str(exc)
            })
            print(f"[{k}/200] {symbol}: ERROR {exc}", flush=True)

    trade_df = pd.DataFrame(trades)
    quality_df = pd.DataFrame(quality)
    quality_df.to_csv(OUTPUT_DIR / "data_quality.csv", index=False)
    pd.DataFrame(errors).to_csv(OUTPUT_DIR / "stock_errors.csv", index=False)
    trade_df.to_csv(OUTPUT_DIR / "all_trades.csv", index=False)

    if not trade_df.empty:
        summary = summarize(trade_df)
        summary.to_csv(OUTPUT_DIR / "configuration_summary.csv", index=False)

        yearly = trade_df.copy()
        yearly["Exit Year"] = pd.to_datetime(yearly["Exit Date"]).dt.year
        yearly_rows = []
        year_keys = [
            "Exit Method", "Lookback", "Breakout Buffer Pct", "Volume Threshold", "Exit Year"
        ]
        for key, group in yearly.groupby(year_keys, dropna=False):
            r = group["Net Return Pct"]
            yearly_rows.append({
                **dict(zip(year_keys, key)), "Trades": len(group),
                "Win Rate Pct": round((r > 0).mean() * 100, 2),
                "Average Net Return Pct": round(r.mean(), 3),
                "Median Net Return Pct": round(r.median(), 3),
                "Profit Factor": profit_factor(r)
            })
        pd.DataFrame(yearly_rows).to_csv(OUTPUT_DIR / "yearly_summary.csv", index=False)

        # Paired comparison: both exit methods use the same signal and entry.
        pair_keys = [
            "Symbol", "Lookback", "Breakout Buffer Pct", "Volume Threshold", "Signal Date", "Entry Date"
        ]
        pivot = trade_df.pivot_table(
            index=pair_keys, columns="Exit Method", values="Net Return Pct", aggfunc="first"
        ).reset_index()
        if {"ema50_full_exit", "50pct_at_10pct_then_ema50"}.issubset(pivot.columns):
            pivot["Runner Method Improvement Pct Points"] = (
                pivot["50pct_at_10pct_then_ema50"] - pivot["ema50_full_exit"]
            )
            pivot.to_csv(OUTPUT_DIR / "paired_exit_comparison.csv", index=False)

        trade_df.sort_values("Net Return Pct", ascending=False).head(100).to_csv(
            OUTPUT_DIR / "top_100_trades.csv", index=False
        )

    manifest = {
        "version": "V2", "created_utc": datetime.now(timezone.utc).isoformat(),
        "universe_expected": EXPECTED_STOCKS, "stocks_found": len(files),
        "stocks_passed": int((quality_df.Status == "PASS").sum()),
        "stocks_failed": int((quality_df.Status == "FAIL").sum()),
        "trade_records": len(trade_df), "lookbacks_sessions": LOOKBACKS,
        "breakout_buffers_pct": [0, 1], "volume_thresholds": VOLUME_THRESHOLDS,
        "trend_filter": "Removed as a separate dimension; V1 showed EMA50 filter duplicated the no-filter results.",
        "entry": "Next session open after completed daily close breakout",
        "initial_stop": "2 ATR below entry",
        "exit_methods": {
            "A": "Full position exits at initial stop, daily close below EMA50, or 250-session horizon.",
            "B": "Sell 50% at +10% (gap open or target price if intraday high touches target); hold 50% runner to initial stop, daily close below EMA50, or 250-session horizon."
        },
        "same_day_ambiguity": "If both stop and +10% target are touched in one daily candle, stop is assumed first.",
        "round_trip_cost_pct": ROUND_TRIP_COST_PCT,
        "survivorship_bias": "Current Nifty 200 constituents only; historical membership not reconstructed.",
        "benchmark": "Not included in V2; benchmark comparison remains a required validation step."
    }
    (OUTPUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    if len(quality_df) != EXPECTED_STOCKS:
        raise RuntimeError("Not all 200 symbols accounted for")

if __name__ == "__main__":
    main()
