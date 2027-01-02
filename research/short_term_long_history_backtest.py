"""Long-history Short-Term strategy event study using NSE EOD + PIT Nifty 500.

This is deliberately an event study, not a portfolio backtest. It uses the exact
live Short-Term entry rule as baseline, next-session OPEN entries, and forward
close exits. Overlapping signals are retained and clearly reported.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REGIMES = {
    "2005-2007": ("2005-01-01", "2007-12-31"),
    "2008-2009": ("2008-01-01", "2009-12-31"),
    "2010-2013": ("2010-01-01", "2013-12-31"),
    "2014-2017": ("2014-01-01", "2017-12-31"),
    "2018-2019": ("2018-01-01", "2019-12-31"),
    "2020-2021": ("2020-01-01", "2021-12-31"),
    "2022": ("2022-01-01", "2022-12-31"),
    "2023-2024": ("2023-01-01", "2024-12-31"),
    "2025-2026": ("2025-01-01", "2026-12-31"),
}

def indicators(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").copy()
    c, h, l, v = g.close, g.high, g.low, g.volume
    e20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
    e50 = c.ewm(span=50, adjust=False, min_periods=50).mean()
    e200 = c.ewm(span=200, adjust=False, min_periods=200).mean()
    prev_c = c.shift()
    tr = pd.concat([(h-l), (h-prev_c).abs(), (l-prev_c).abs()], axis=1).max(axis=1)
    up, down = h.diff(), -l.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr
    dx = 100 * (plus_di-minus_di).abs() / (plus_di+minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    vol_avg = v.shift(1).rolling(20, min_periods=20).mean()
    baseline = (c > e50) & (e50 > e200) & (e50 > e50.shift(10)) & (l <= e20) & (c > e20) & (c > prev_c)
    # Strict bullish engulfing: previous red body, current green body, current body
    # fully covers previous real body.
    engulf = (c > g.open) & (prev_c < g.open.shift()) & (g.open <= prev_c) & (c >= g.open.shift())
    g["baseline"] = baseline
    g["adx20"] = baseline & (adx > 20)
    g["adx25"] = baseline & (adx > 25)
    g["volume12"] = baseline & (v >= 1.2 * vol_avg)
    g["volume15"] = baseline & (v >= 1.5 * vol_avg)
    g["baseline_adx20_vol12"] = baseline & (adx > 20) & (v >= 1.2 * vol_avg)
    g["engulfing"] = baseline & engulf
    # All entries occur at next session open; exits are horizon close.
    g["entry_open"] = g.open.shift(-1)
    for n in (5, 10, 20, 40):
        g[f"exit_{n}"] = c.shift(-n)
        g[f"ret_{n}"] = g[f"exit_{n}"] / g.entry_open - 1
    return g

def metrics(x: pd.DataFrame, strategy: str, horizon: int, cost: float) -> dict:
    col = f"ret_{horizon}"
    z = x.loc[x[strategy] & x[col].notna() & (x.entry_open > 0), col] - cost
    wins = z[z > 0]
    losses = z[z < 0]
    gp, gl = wins.sum(), -losses.sum()
    return {
        "strategy": strategy, "horizon_sessions": horizon, "round_trip_cost_pct": round(cost*100, 2),
        "trades": int(len(z)), "win_rate_pct": round(float((z > 0).mean()*100), 2) if len(z) else None,
        "avg_net_return_pct": round(float(z.mean()*100), 3) if len(z) else None,
        "median_net_return_pct": round(float(z.median()*100), 3) if len(z) else None,
        "profit_factor": round(float(gp/gl), 3) if gl > 0 else (None if gp == 0 else "inf"),
        "expectancy_pct": round(float(z.mean()*100), 3) if len(z) else None,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nse-repo", required=True, help="Path to NSEDATA4ME main/code checkout with data/ restored")
    ap.add_argument("--pit-file", required=True, help="Path to pit_nifty_500.parquet")
    ap.add_argument("--out", default="short_term_long_history_results")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.nse_repo).resolve()))
    from loader import load_data

    pit = pd.read_parquet(args.pit_file)
    pit["isin"] = pit["isin"].astype(str).str.strip()
    pit["pit_available_date"] = pd.to_datetime(pit.pit_available_date)
    pit = pit[["isin", "pit_available_date"]].drop_duplicates()
    # Construct membership spells from consecutive monthly PIT snapshots.
    snapshot_dates = np.sort(pit["pit_available_date"].drop_duplicates().to_numpy(dtype="datetime64[ns]"))
    pit["snapshot_no"] = np.searchsorted(snapshot_dates, pit["pit_available_date"].to_numpy(dtype="datetime64[ns]"))
    spells = []
    for isin, g in pit.sort_values("pit_available_date").groupby("isin"):
        dates = g["pit_available_date"].to_numpy(dtype="datetime64[ns]")
        start = dates[0]
        prev_no = int(np.searchsorted(snapshot_dates, dates[0]))
        for d in dates[1:]:
            no = int(np.searchsorted(snapshot_dates, d))
            if no != prev_no + 1:
                end = snapshot_dates[prev_no + 1]
                spells.append((isin, start, end))
                start = d
            prev_no = no
        end_no = prev_no + 1
        end = snapshot_dates[end_no] if end_no < len(snapshot_dates) else np.datetime64("2262-04-11")
        spells.append((isin, start, end))
    spells = pd.DataFrame(spells, columns=["isin", "spell_start", "spell_end"])
    data = load_data(start_date="2005-01-01", include_delisted=True, include_sme=False,
                     adjusted=True, columns=["date", "symbol", "isin", "open", "high", "low", "close", "volume"])
    if data.empty:
        raise RuntimeError("NSE EOD loader returned no price rows")
    data["date"] = pd.to_datetime(data.date)
    data["isin"] = data["isin"].astype(str).str.strip()
    data = data.dropna(subset=["isin", "open", "high", "low", "close", "volume"])
    # Filter each security's daily rows to its reconstructed PIT membership spells.
    data = data.sort_values(["date", "isin"])
    chunks = []
    for isin, g in data.groupby("isin", sort=False):
        m = spells[spells["isin"] == isin]
        if m.empty:
            continue
        dates = g["date"].to_numpy(dtype="datetime64[ns]")
        starts = m["spell_start"].to_numpy(dtype="datetime64[ns]")
        ends = m["spell_end"].to_numpy(dtype="datetime64[ns]")
        idx = np.searchsorted(starts, dates, side="right") - 1
        valid = idx >= 0
        keep = np.zeros(len(g), dtype=bool)
        keep[valid] = dates[valid] < ends[idx[valid]]
        if keep.any():
            chunks.append(g.loc[keep].copy())
    if not chunks:
        raise RuntimeError("No overlap between PIT ISINs and NSE EOD ISINs; inspect identifier mapping")
    data = pd.concat(chunks, ignore_index=True)
    groups = []
    for _, g in data.groupby("isin", sort=False):
        if len(g) >= 220:
            groups.append(indicators(g))
    x = pd.concat(groups, ignore_index=True)
    strategies = ["baseline", "adx20", "adx25", "volume12", "volume15", "baseline_adx20_vol12", "engulfing"]
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for cost in (0.003, 0.005, 0.0075):
        for horizon in (5, 10, 20, 40):
            for s in strategies:
                rows.append(metrics(x, s, horizon, cost))
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "strategy_summary.csv", index=False)
    annual = []
    for year, g in x.groupby(x.date.dt.year):
        for s in strategies:
            r = metrics(g, s, 20, 0.005)
            r["year"] = int(year); annual.append(r)
    pd.DataFrame(annual).to_csv(outdir / "annual_20_session.csv", index=False)
    regime = []
    for name, (start, end) in REGIMES.items():
        g = x[(x.date >= start) & (x.date <= end)]
        for s in strategies:
            r = metrics(g, s, 20, 0.005); r["regime"] = name; regime.append(r)
    pd.DataFrame(regime).to_csv(outdir / "regime_20_session.csv", index=False)
    audit = {
        "price_rows_after_pit_filter": int(len(data)),
        "unique_isins": int(data["isin"].nunique()),
        "signal_rows": {s: int(x[s].sum()) for s in strategies},
        "first_price_date": str(data.date.min().date()),
        "last_price_date": str(data.date.max().date()),
        "pit_first_available": str(pit.pit_available_date.min().date()),
        "pit_last_available": str(pit.pit_available_date.max().date()),
        "note": "Event study only; overlapping signals are retained. Not a max-3-position portfolio simulation. Returns exclude dividends/rights not present in source adjustments. Cost is a flat round-trip haircut, not a broker-contract-note reconstruction."
    }
    (outdir / "data_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    print(summary[(summary.horizon_sessions == 20) & (summary.round_trip_cost_pct == 0.5)].to_string(index=False))

if __name__ == "__main__":
    main()
