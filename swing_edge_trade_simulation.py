"""Trade-level exit simulation using saved daily OHLCV paths.

Research only. Entry is next-session open. If stop and target are both touched
on one bar, stop is assumed first. Runner EMA20 exit is next-session open after
two completed closes below EMA20. No portfolio sizing is implied.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("swing_edge_results")
BARS = ROOT / "daily_bars.csv"
SIGNALS = ROOT / "signals.csv"
HORIZONS = (10, 20, 40)
COSTS = (0.30, 0.50, 0.75)  # estimated round-trip cost in percent


def load_data():
    bars = pd.read_csv(BARS, parse_dates=["date"])
    signals = pd.read_csv(SIGNALS, parse_dates=["Signal Date"])
    required = {"Symbol", "date", "open", "high", "low", "close", "ema20", "atr14"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError(f"daily_bars.csv missing columns: {sorted(missing)}")
    panels = {}
    for symbol, g in bars.groupby("Symbol"):
        panels[symbol] = g.sort_values("date").reset_index(drop=True)
    return panels, signals


def trade_one(d, signal_idx, horizon, cost_pct):
    entry_idx = signal_idx + 1
    end_idx = entry_idx + horizon - 1
    if end_idx >= len(d):
        return None
    entry = float(d.iloc[entry_idx].open)
    atr = float(d.iloc[signal_idx].atr14)
    if not np.isfinite(entry) or entry <= 0 or not np.isfinite(atr) or atr <= 0:
        return None

    risk = 1.5 * atr
    stop = entry - risk
    target = entry + 2.0 * risk
    if stop <= 0:
        return None

    remaining = 1.0
    realized = 0.0
    exit_weight = 0.0
    exit_date = None
    exit_reason = "TIME_EXIT"
    partial_done = False
    below_count = 0
    min_low = float("inf")
    max_high = 0.0

    for j in range(entry_idx, end_idx + 1):
        bar = d.iloc[j]
        o, h, l, c = map(float, (bar.open, bar.high, bar.low, bar.close))
        min_low = min(min_low, l)
        max_high = max(max_high, h)

        # Original protective stop applies to all remaining shares.
        stop_hit = o <= stop or l <= stop
        target_hit = (not partial_done) and h >= target

        # Conservative sequencing: if both levels occur in one daily candle,
        # stop wins; do not assume an unobservable intraday path.
        if stop_hit:
            fill = min(o, stop) if o <= stop else stop
            realized += remaining * (fill / entry - 1) * 100
            exit_weight += remaining
            remaining = 0.0
            exit_date = bar.date
            exit_reason = "INITIAL_STOP"
            break

        if target_hit:
            realized += 0.5 * (target / entry - 1) * 100
            exit_weight += 0.5
            remaining = 0.5
            partial_done = True
            exit_date = bar.date
            exit_reason = "PARTIAL_2R"

        # EMA runner rule uses completed closes only; execute at next open.
        if partial_done and remaining > 0:
            below_count = below_count + 1 if c < float(bar.ema20) else 0
            if below_count >= 2:
                if j + 1 <= end_idx:
                    fill = float(d.iloc[j + 1].open)
                    realized += remaining * (fill / entry - 1) * 100
                    exit_weight += remaining
                    remaining = 0.0
                    exit_date = d.iloc[j + 1].date
                    exit_reason = "EMA20_TWO_CLOSES"
                    break

    if remaining > 0:
        bar = d.iloc[end_idx]
        fill = float(bar.close)
        realized += remaining * (fill / entry - 1) * 100
        exit_weight += remaining
        exit_date = bar.date
        if partial_done:
            exit_reason = "PARTIAL_PLUS_TIME"
        else:
            exit_reason = "TIME_EXIT"

    # Cost is charged on entry notional and on each weighted exit notional.
    # This equals the configured round-trip cost for a fully exited position.
    cost = cost_pct / 2 + (cost_pct / 2) * exit_weight
    net = realized - cost
    return {
        "Entry Date": d.iloc[entry_idx].date,
        "Exit Date": pd.Timestamp(exit_date),
        "Entry Price": entry,
        "Initial Stop": stop,
        "Target 2R": target,
        "Net Return %": net,
        "Exit Reason": exit_reason,
        "Partial Taken": partial_done,
        "MFE %": (max_high / entry - 1) * 100,
        "MAE %": (min_low / entry - 1) * 100,
        "Cost %": cost,
    }


def fixed_exit(d, signal_idx, horizon, cost_pct):
    entry_idx = signal_idx + 1
    end_idx = entry_idx + horizon - 1
    if end_idx >= len(d):
        return None
    entry = float(d.iloc[entry_idx].open)
    close = float(d.iloc[end_idx].close)
    gross = (close / entry - 1) * 100
    return {
        "Entry Date": d.iloc[entry_idx].date,
        "Exit Date": d.iloc[end_idx].date,
        "Entry Price": entry,
        "Initial Stop": np.nan,
        "Target 2R": np.nan,
        "Net Return %": gross - cost_pct,
        "Exit Reason": "FIXED_HORIZON_CLOSE",
        "Partial Taken": False,
        "MFE %": (float(d.iloc[entry_idx:end_idx+1].high.max()) / entry - 1) * 100,
        "MAE %": (float(d.iloc[entry_idx:end_idx+1].low.min()) / entry - 1) * 100,
        "Cost %": cost_pct,
    }


def summarize(df, group_cols):
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        r = g["Net Return %"].dropna()
        gains, losses = r[r > 0].sum(), -r[r < 0].sum()
        row = dict(zip(group_cols, keys))
        row.update({
            "Trades": len(r),
            "Win Rate %": round((r > 0).mean() * 100, 2) if len(r) else 0,
            "Average Net %": round(r.mean(), 3) if len(r) else 0,
            "Median Net %": round(r.median(), 3) if len(r) else 0,
            "Profit Factor": round(gains / losses, 3) if losses else np.inf,
            "Partial Rate %": round(g["Partial Taken"].mean() * 100, 2),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    panels, signals = load_data()
    trades = []
    for sig in signals.to_dict("records"):
        symbol = sig["Symbol"]
        d = panels.get(symbol)
        if d is None:
            continue
        matches = d.index[d.date == pd.Timestamp(sig["Signal Date"])]
        if len(matches) == 0:
            continue
        si = int(matches[0])
        for horizon in HORIZONS:
            for cost in COSTS:
                base = {**sig, "Horizon Sessions": horizon, "Cost Assumption %": cost}
                managed = trade_one(d, si, horizon, cost)
                fixed = fixed_exit(d, si, horizon, cost)
                if managed:
                    trades.append({**base, "Exit Model": "HALF_AT_2R_RUNNER_EMA20", **managed})
                if fixed:
                    trades.append({**base, "Exit Model": "FIXED_HORIZON", **fixed})

    out = pd.DataFrame(trades)
    if out.empty:
        raise RuntimeError("No simulated trades were produced.")
    out.to_csv(ROOT / "trade_level_outcomes.csv", index=False)
    overall = summarize(out, ["Method", "Exit Model", "Horizon Sessions", "Cost Assumption %"])
    overall.to_csv(ROOT / "trade_level_summary.csv", index=False)
    out["Year"] = pd.to_datetime(out["Entry Date"]).dt.year
    annual = summarize(out, ["Method", "Exit Model", "Horizon Sessions", "Cost Assumption %", "Year"])
    annual.to_csv(ROOT / "trade_level_annual_summary.csv", index=False)
    print("=== TRADE-LEVEL EXIT COMPARISON ===")
    print(overall.to_string(index=False))
    print("\n=== ANNUAL TRADE-LEVEL RESULTS ===")
    print(annual.to_string(index=False))
    print(f"Simulated rows: {len(out)}")


if __name__ == "__main__":
    main()
