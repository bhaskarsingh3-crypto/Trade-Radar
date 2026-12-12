"""V10 fixed-rule out-of-sample audit of V9 trades.
Runs the unchanged V9 signal engine once, then reports fixed 35%-width,
unfiltered positional/swing results split into development and later-period
validation. Prior V8/V9 exploration means this is NOT a pristine untouched holdout.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import flat_base_v9_research as v9

OUT = Path("flat_base_v10_results")
CUTOFF = pd.Timestamp("2023-12-31")
FIXED_WIDTH = 35
FIXED_CANDLE = "NONE"


def metrics(frame, label, period):
    if frame.empty:
        return {"Strategy": label, "Period": period, "Trades": 0}
    r = pd.to_numeric(frame["Net Return %"], errors="coerce").dropna()
    wins, losses = r[r > 0], r[r < 0]
    gp, gl = wins.sum(), abs(losses.sum())
    curve = (1 + r / 100).cumprod()
    dd = (curve / curve.cummax() - 1).min() * 100
    return {
        "Strategy": label, "Period": period, "Trades": len(r),
        "Win Rate %": round((r > 0).mean() * 100, 2),
        "Average Net Return %": round(r.mean(), 3),
        "Median Net Return %": round(r.median(), 3),
        "Profit Factor": round(gp / gl, 3) if gl else (float("inf") if gp else 0),
        "Average Net R": round(pd.to_numeric(frame.loc[r.index, "Net R"], errors="coerce").mean(), 3),
        "Sequential Trade Drawdown %": round(dd, 3),
    }


def main():
    # Re-run the exact V9 historical signal/simulation engine; no V10 tuning.
    v9.main()
    trades_path = v9.OUTPUT / "v9_trades.csv"
    if not trades_path.exists():
        raise RuntimeError("V9 trade output was not produced.")
    trades = pd.read_csv(trades_path)
    if trades.empty:
        raise RuntimeError("V9 produced no trades; cannot perform V10 validation.")

    trades["Signal Date"] = pd.to_datetime(trades["Signal Date"], errors="coerce")
    trades = trades.dropna(subset=["Signal Date"])
    fixed = trades[
        (pd.to_numeric(trades["Width Limit %"], errors="coerce") == FIXED_WIDTH)
        & (trades["Candle Filter"] == FIXED_CANDLE)
        & (trades["Base Category"].isin(["SWING", "POSITIONAL"]))
        & (trades["Filter Variant"].isin(["BASELINE", "RELATIVE_STRENGTH"]))
    ].copy()
    if fixed.empty:
        raise RuntimeError("No trades found for the pre-registered V10 rule set.")

    strategies = [
        ("BUY positional baseline", "BUY", "POSITIONAL", "BASELINE"),
        ("BUY positional relative strength", "BUY", "POSITIONAL", "RELATIVE_STRENGTH"),
        ("Strong Watch positional baseline", "STRONG WATCH", "POSITIONAL", "BASELINE"),
        ("Strong Watch positional relative strength", "STRONG WATCH", "POSITIONAL", "RELATIVE_STRENGTH"),
        ("BUY swing baseline", "BUY", "SWING", "BASELINE"),
        ("Strong Watch swing baseline", "STRONG WATCH", "SWING", "BASELINE"),
    ]
    rows, yearly = [], []
    for label, action, category, variant in strategies:
        g = fixed[
            (fixed["Signal Category"] == action)
            & (fixed["Base Category"] == category)
            & (fixed["Filter Variant"] == variant)
            & (pd.to_numeric(fixed["Holding Horizon"], errors="coerce") == 40)
        ].sort_values(["Signal Date", "Symbol"])
        exit_dates = pd.to_datetime(g["Exit Date"], errors="coerce")
        train = g[(g["Signal Date"] <= CUTOFF) & (exit_dates <= CUTOFF)]
        test = g[g["Signal Date"] > CUTOFF]
        rows.append(metrics(train, label, "DEVELOPMENT <= 2023-12-31"))
        rows.append(metrics(test, label, "OUT_OF_SAMPLE >= 2024-01-01"))
        rows.append(metrics(g, label, "ALL YEARS (context only)"))
        for year, yg in g.groupby(g["Signal Date"].dt.year):
            yearly.append(metrics(yg, label, str(year)))

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "v10_train_vs_test.csv", index=False)
    pd.DataFrame(yearly).to_csv(OUT / "v10_yearly_results.csv", index=False)
    fixed.to_csv(OUT / "v10_fixed_rule_trades.csv", index=False)
    (OUT / "V10_LIMITATIONS.txt").write_text(
        "Fixed, pre-registered evaluation: width limit 35%, no breakout-candle filter, "
        "40-session horizon. Trades without a complete holding horizon at the end of the "
        "available data are excluded. Development period ends 2023-12-31; later-period "
        "validation begins 2024-01-01. This is not a pristine holdout because prior research "
        "inspected some later-year results. The same current Nifty 200 constituent list is used "
        "for historical signals, so survivorship bias is NOT removed. Trade-level sequential "
        "drawdown is not a concurrent portfolio drawdown. Costs follow the V9 model. This is "
        "historical research, not a live performance guarantee.\n",
        encoding="utf-8",
    )
    print("V10 complete. Fixed-rule trades:", len(fixed))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
