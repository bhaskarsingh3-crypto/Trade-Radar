"""Compare three ATR-protected swing exit variants on saved daily bars."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("swing_edge_results")
HORIZONS = (10, 20, 40)
COSTS = (0.30, 0.50, 0.75)
ATR_MULTIPLE = 1.5


def simulate(d, si, horizon, cost, model):
    ei, end = si + 1, si + horizon
    if end >= len(d):
        return None
    entry = float(d.iloc[ei].open)
    atr = float(d.iloc[si].atr14)
    if not np.isfinite(entry) or entry <= 0 or not np.isfinite(atr) or atr <= 0:
        return None
    stop = entry - ATR_MULTIPLE * atr
    target = entry + 2 * ATR_MULTIPLE * atr
    if stop <= 0:
        return None

    remaining, gross = 1.0, 0.0
    partial, below, exit_date, reason = False, 0, None, "TIME_EXIT"
    exit_weight = 0.0
    max_high, min_low = 0.0, float("inf")

    for j in range(ei, end + 1):
        b = d.iloc[j]
        o, h, l, c = map(float, (b.open, b.high, b.low, b.close))
        max_high, min_low = max(max_high, h), min(min_low, l)

        # Conservative daily-bar sequencing: protective stop wins if both
        # stop and target are touched in the same candle.
        stop_hit = o <= stop or l <= stop
        if stop_hit:
            fill = min(o, stop) if o <= stop else stop
            gross += remaining * (fill / entry - 1) * 100
            exit_weight += remaining
            remaining = 0
            exit_date, reason = b.date, "ATR_STOP"
            break

        target_hit = h >= target
        if model != "ATR_STOP_ONLY" and not partial and target_hit:
            gross += 0.5 * (target / entry - 1) * 100
            exit_weight += 0.5
            remaining, partial = 0.5, True
            exit_date, reason = b.date, "HALF_AT_2R"

        if model == "HALF_AT_2R_EMA20" and partial and remaining:
            below = below + 1 if c < float(b.ema20) else 0
            if below >= 2:
                if j + 1 <= end:
                    fill = float(d.iloc[j + 1].open)
                    gross += remaining * (fill / entry - 1) * 100
                    exit_weight += remaining
                    remaining = 0
                    exit_date, reason = d.iloc[j + 1].date, "EMA20_TWO_CLOSES"
                    break

    if remaining:
        fill = float(d.iloc[end].close)
        gross += remaining * (fill / entry - 1) * 100
        exit_weight += remaining
        exit_date = d.iloc[end].date
        if model == "ATR_STOP_ONLY":
            reason = "TIME_EXIT"
        elif partial:
            reason = "HALF_AT_2R_PLUS_TIME"
        else:
            reason = "TIME_EXIT"

    # Half the round-trip estimate on entry and half weighted by exit notional.
    net = gross - cost / 2 - cost / 2 * exit_weight
    return {
        "Entry Date": d.iloc[ei].date, "Exit Date": pd.Timestamp(exit_date),
        "Entry Price": entry, "Initial Stop": stop, "Target 2R": target,
        "Net Return %": net, "Exit Reason": reason,
        "Partial Taken": partial, "MFE %": (max_high / entry - 1) * 100,
        "MAE %": (min_low / entry - 1) * 100,
        "Cost %": cost / 2 + cost / 2 * exit_weight,
    }


def summarize(df, keys):
    rows = []
    for values, g in df.groupby(keys, dropna=False):
        if not isinstance(values, tuple):
            values = (values,)
        r = g["Net Return %"].dropna()
        win = r[r > 0].sum()
        loss = -r[r < 0].sum()
        row = dict(zip(keys, values))
        row.update({
            "Trades": len(r),
            "Win Rate %": round((r > 0).mean() * 100, 2) if len(r) else 0,
            "Average Net %": round(r.mean(), 3) if len(r) else 0,
            "Median Net %": round(r.median(), 3) if len(r) else 0,
            "Profit Factor": round(win / loss, 3) if loss else np.inf,
            "Partial Rate %": round(g["Partial Taken"].mean() * 100, 2),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    bars = pd.read_csv(ROOT / "daily_bars.csv", parse_dates=["date"])
    signals = pd.read_csv(ROOT / "signals.csv", parse_dates=["Signal Date"])
    panels = {s: g.sort_values("date").reset_index(drop=True)
              for s, g in bars.groupby("Symbol")}
    rows = []
    models = ("ATR_STOP_ONLY", "HALF_AT_2R_TIME", "HALF_AT_2R_EMA20")
    for sig in signals.to_dict("records"):
        d = panels.get(sig["Symbol"])
        if d is None:
            continue
        idx = d.index[d.date == pd.Timestamp(sig["Signal Date"])]
        if len(idx) == 0:
            continue
        si = int(idx[0])
        for h in HORIZONS:
            for cost in COSTS:
                for model in models:
                    result = simulate(d, si, h, cost, model)
                    if result:
                        rows.append({**sig, "Horizon Sessions": h,
                                     "Cost Assumption %": cost,
                                     "Exit Model": model, **result})
    out = pd.DataFrame(rows)
    if out.empty:
        raise RuntimeError("No trade simulations generated.")
    out.to_csv(ROOT / "exit_variant_outcomes.csv", index=False)
    overall = summarize(out, ["Method", "Exit Model", "Horizon Sessions", "Cost Assumption %"])
    overall.to_csv(ROOT / "exit_variant_summary.csv", index=False)
    out["Year"] = pd.to_datetime(out["Entry Date"]).dt.year
    annual = summarize(out, ["Method", "Exit Model", "Horizon Sessions", "Cost Assumption %", "Year"])
    annual.to_csv(ROOT / "exit_variant_annual_summary.csv", index=False)
    print("=== EXIT VARIANT SUMMARY ===")
    print(overall.to_string(index=False))
    print("\n=== ANNUAL EXIT VARIANTS ===")
    print(annual.to_string(index=False))
    print(f"Rows simulated: {len(out)}")


if __name__ == "__main__":
    main()
