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
    g["atr"] = atr
    g["mom63"] = c / c.shift(63) - 1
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



def portfolio_simulation(x: pd.DataFrame, strategy: str, target_pct: float, cost: float = 0.005,
                         max_positions: int = 3, max_hold: int = 20) -> tuple[dict, pd.DataFrame]:
    """Conservative daily OHLC simulation; one equal-weight slot per position.

    Entry next session open. Initial stop = 1.5 x signal-day ATR. Target is a
    fixed percentage. If stop and target both trade during a session, stop wins.
    Intraday exits do not free a slot for a same-day new entry. Existing positions
    are never pyramided. Time exit is close of the 20th session after entry.
    """
    need = ["isin", "date", "open", "high", "low", "close", "baseline", strategy,
            "entry_open", "atr", "mom63"]
    d = x[need].copy().sort_values(["date", "isin"]).reset_index(drop=True)
    signals = d[d[strategy] & d.entry_open.notna() & d.atr.notna() & (d.entry_open > 0)].copy()
    signals["entry_date"] = signals.groupby("isin").date.shift(-1)
    # entry_open was precomputed from next row; get actual next row date directly.
    date_map = d.groupby("isin")["date"].shift(-1)
    signals["entry_date"] = date_map.loc[signals.index]
    signals = signals.dropna(subset=["entry_date"])
    by_day = {day: g.sort_values(["mom63", "isin"], ascending=[False, True])
              for day, g in signals.groupby("entry_date")}
    bars_by_day = {day: g for day, g in d.groupby("date")}
    all_days = sorted(bars_by_day)
    held = {}
    trades = []
    for day in all_days:
        bars = bars_by_day[day].set_index("isin")
        # Process gap-through exits at open first; other stop/target exits consume
        # the slot for the whole session, even if they occur intraday.
        for isin in list(held):
            if isin not in bars.index:
                continue
            pos = held[isin]; bar = bars.loc[isin]
            if bar.open <= pos["stop"]:
                px = float(bar.open); reason = "gap_stop"
                trades.append({**pos, "exit_date": day, "exit_price": px, "exit_reason": reason})
                del held[isin]
            elif bar.open >= pos["target"]:
                px = float(bar.open); reason = "gap_target"
                trades.append({**pos, "exit_date": day, "exit_price": px, "exit_reason": reason})
                del held[isin]
        # Fill new positions at today's open, ranked by the live scanner's 63d momentum.
        candidates = by_day.get(day)
        if candidates is not None:
            for _, sig in candidates.iterrows():
                isin = sig.isin
                if len(held) >= max_positions:
                    break
                if isin in held or isin not in bars.index:
                    continue
                entry = float(bars.loc[isin].open)
                if not np.isfinite(entry) or entry <= 0:
                    continue
                atr = float(sig.atr)
                held[isin] = {"isin": isin, "signal_date": sig.date, "entry_date": day,
                              "entry_price": entry, "stop": entry - 1.5 * atr,
                              "target": entry * (1 + target_pct), "mom63": float(sig.mom63)}
        # Evaluate intraday stop/target, conservative stop-first ambiguity.
        for isin in list(held):
            if isin not in bars.index:
                continue
            pos = held[isin]; bar = bars.loc[isin]
            stop_hit = float(bar.low) <= pos["stop"]
            target_hit = float(bar.high) >= pos["target"]
            if stop_hit or target_hit:
                if stop_hit:
                    px = min(float(bar.open), pos["stop"]) if float(bar.open) < pos["stop"] else pos["stop"]
                    reason = "stop"
                else:
                    px = max(float(bar.open), pos["target"]) if float(bar.open) > pos["target"] else pos["target"]
                    reason = "target"
                trades.append({**pos, "exit_date": day, "exit_price": px, "exit_reason": reason})
                del held[isin]
            elif (pd.Timestamp(day) - pd.Timestamp(pos["entry_date"])).days >= 50:
                # Calendar-day fallback is not used as the holding clock; the
                # session count is tracked from available daily bars below.
                pass
        # Time exits are session-count based. Track age using date position.
        for isin in list(held):
            pos = held[isin]
            entry_idx = all_days.index(pos["entry_date"])
            if all_days.index(day) - entry_idx >= max_hold and isin in bars.index:
                px = float(bars.loc[isin].close)
                trades.append({**pos, "exit_date": day, "exit_price": px, "exit_reason": "time"})
                del held[isin]
    # Mark remaining positions at final close.
    if all_days:
        last_day = all_days[-1]; last_bars = bars_by_day[last_day].set_index("isin")
        for isin, pos in held.items():
            if isin in last_bars.index:
                trades.append({**pos, "exit_date": last_day, "exit_price": float(last_bars.loc[isin].close),
                               "exit_reason": "end_of_test"})
    t = pd.DataFrame(trades)
    if t.empty:
        return {"strategy": strategy, "target_pct": target_pct*100, "trades": 0}, t
    t["net_return_pct"] = ((t.exit_price / t.entry_price - 1) - cost) * 100
    wins = t.loc[t.net_return_pct > 0, "net_return_pct"].sum()
    losses = -t.loc[t.net_return_pct < 0, "net_return_pct"].sum()
    stats = {"strategy": strategy, "target_pct": target_pct*100, "max_positions": max_positions,
             "max_hold_sessions": max_hold, "cost_pct": cost*100, "trades": int(len(t)),
             "win_rate_pct": round(float((t.net_return_pct > 0).mean()*100), 2),
             "avg_net_return_pct": round(float(t.net_return_pct.mean()), 3),
             "median_net_return_pct": round(float(t.net_return_pct.median()), 3),
             "profit_factor": round(float(wins/losses), 3) if losses > 0 else None,
             "target_exit_pct": round(float((t.exit_reason.isin(["target", "gap_target"])).mean()*100), 2),
             "stop_exit_pct": round(float((t.exit_reason.isin(["stop", "gap_stop"])).mean()*100), 2),
             "time_or_eot_exit_pct": round(float(t.exit_reason.isin(["time", "end_of_test"]).mean()*100), 2)}
    return stats, t


def load_raw_nse_history(repo_path: str, pit: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Load raw daily NSE OHLCV and backward-adjust historical splits/bonuses."""
    root = Path(repo_path)
    files = sorted((root / "NSE/RawDataOHLCV/parquet").glob("*.parquet"))
    if not files:
        raise RuntimeError(f"No monthly NSE Parquet files found under {root}")
    pit_isins = set(pit["isin"].astype(str).str.strip())
    frames = []
    for file in files:
        if file.stem < "2004-01":
            continue
        q = pd.read_parquet(file, columns=["SYMBOL", "SERIES", "DATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "ISIN"])
        q = q[(q["SERIES"].astype(str) == "EQ") & q["ISIN"].astype(str).isin(pit_isins)]
        if not q.empty:
            frames.append(q)
    if not frames:
        raise RuntimeError("No OHLCV rows matched the PIT Nifty 500 ISIN universe")
    data = pd.concat(frames, ignore_index=True)
    data = data.rename(columns={"DATE":"date", "SYMBOL":"symbol", "ISIN":"isin",
                                "OPEN":"open", "HIGH":"high", "LOW":"low",
                                "CLOSE":"close", "VOLUME":"volume"})
    data["date"] = pd.to_datetime(data["date"])
    data["isin"] = data["isin"].astype(str).str.strip()
    data["symbol"] = data["symbol"].astype(str).str.upper().str.strip()
    data = data.dropna(subset=["isin","open","high","low","close","volume"])
    data = data.sort_values(["isin","date"]).reset_index(drop=True)
    actions_path = root / "NSE/RawData/CorporateActions.csv"
    actions = pd.read_csv(actions_path, dtype=str).fillna("")
    actions["ex_date_parsed"] = pd.to_datetime(actions["EX-DATE"], dayfirst=True, errors="coerce", format="mixed")
    import re
    parsed = []
    for _, a in actions.iterrows():
        factor = 1.0
        matched = False
        bm = re.search(r"bonus[^0-9]*(\d+)\s*:\s*(\d+)", str(a.get("PURPOSE","")), re.I)
        if bm:
            new_shares, old_shares = float(bm.group(1)), float(bm.group(2))
            if new_shares > 0 and old_shares > 0:
                factor *= old_shares / (old_shares + new_shares)
                matched = True
        sm = re.search(r"(?:fv\s*)?split[^\n]*?rs\.?\s*(\d+(?:\.\d+)?)\s*/?\s*[-]?\s*to\s*(?:rs\.?\s*|re\.?\s*)(\d+(?:\.\d+)?)", str(a.get("PURPOSE","")), re.I)
        if sm:
            old_fv, new_fv = float(sm.group(1)), float(sm.group(2))
            if old_fv > 0 and new_fv > 0:
                factor *= new_fv / old_fv
                matched = True
        if matched and pd.notna(a["ex_date_parsed"]) and 0 < factor <= 1:
            parsed.append((str(a.get("SYMBOL","")).upper().strip(), a["ex_date_parsed"], factor))
    by_symbol = {s:g.sort_values("date") for s,g in data.groupby("symbol", sort=False)}
    resolved = []
    for symbol, ex_date, factor in parsed:
        g = by_symbol.get(symbol)
        if g is None:
            continue
        dates = g["date"].to_numpy(dtype="datetime64[ns]")
        pos = int(np.searchsorted(dates, np.datetime64(ex_date), side="left"))
        if pos >= len(g) or (pd.Timestamp(dates[pos]) - ex_date).days > 10:
            continue
        resolved.append((str(g.iloc[pos]["isin"]), pd.Timestamp(ex_date), float(factor)))
    ev = pd.DataFrame(resolved, columns=["isin","ex_date","factor"]).drop_duplicates()
    for isin, gidx in data.groupby("isin", sort=False).groups.items():
        e = ev[ev["isin"] == isin].sort_values("ex_date")
        if e.empty:
            continue
        ed = e["ex_date"].to_numpy(dtype="datetime64[ns]")
        ef = e["factor"].to_numpy(dtype=float)
        suffix = np.cumprod(ef[::-1])[::-1]
        gd = data.loc[gidx, "date"].to_numpy(dtype="datetime64[ns]")
        k = np.searchsorted(ed, gd, side="right")
        adj = np.ones(len(gd), dtype=float)
        mask = k < len(ed)
        adj[mask] = suffix[k[mask]]
        for col in ["open","high","low","close"]:
            data.loc[gidx, col] = data.loc[gidx, col].to_numpy(dtype=float) * adj
        data.loc[gidx, "volume"] = data.loc[gidx, "volume"].to_numpy(dtype=float) / adj
    audit = {"raw_price_rows_loaded": int(len(data)), "raw_price_first_date": str(data.date.min().date()),
             "raw_price_last_date": str(data.date.max().date()), "raw_price_unique_isins": int(data["isin"].nunique()),
             "corporate_action_rows": int(len(actions)), "recognized_bonus_split_events": int(len(parsed)),
             "resolved_bonus_split_events": int(len(ev)),
             "corporate_action_note": "Only recognized bonus and face-value split events are backward-adjusted; rights/dividends and ambiguous actions are not adjusted."}
    return data, audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nse-repo", default=None, help="Path to NSEDATA4ME main/code checkout with data/ restored")
    ap.add_argument("--market-data-repo", default=None, help="Path to full NSE raw OHLCV archive repo")
    ap.add_argument("--pit-file", required=True, help="Path to pit_nifty_500.parquet")
    ap.add_argument("--out", default="short_term_long_history_results")
    args = ap.parse_args()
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
    source_audit = {}
    if args.market_data_repo:
        data, source_audit = load_raw_nse_history(args.market_data_repo, pit)
    elif args.nse_repo:
        sys.path.insert(0, str(Path(args.nse_repo).resolve()))
        from loader import load_data
        data = load_data(start_date="2005-01-01", include_delisted=True, include_sme=False,
                         adjusted=True, columns=["date", "symbol", "isin", "open", "high", "low", "close", "volume"])
        if data.empty:
            raise RuntimeError("NSE EOD loader returned no price rows")
        data["date"] = pd.to_datetime(data.date)
        data["isin"] = data["isin"].astype(str).str.strip()
        data = data.dropna(subset=["isin", "open", "high", "low", "close", "volume"])
    else:
        raise RuntimeError("Provide either --nse-repo or --market-data-repo")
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
        **source_audit,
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
    # Portfolio-level follow-up: max 3 concurrent positions, rank by the live
    # scanner's 63-session momentum, next-open entries, 1.5 ATR stop, 20-session
    # time exit, and conservative stop-first OHLC ambiguity.
    portfolio_rows = []
    for s in ["baseline", "adx20", "adx25", "volume12", "volume15", "baseline_adx20_vol12"]:
        for target in (0.03, 0.04):
            st, trades = portfolio_simulation(x, s, target, cost=0.005, max_positions=3, max_hold=20)
            portfolio_rows.append(st)
            if not trades.empty:
                trades.to_csv(outdir / f"portfolio_trades_{s}_target{int(target*100)}.csv", index=False)
    pd.DataFrame(portfolio_rows).to_csv(outdir / "portfolio_summary.csv", index=False)
    print("\\nPORTFOLIO TEST (3 positions):")
    print(pd.DataFrame(portfolio_rows).to_string(index=False))

if __name__ == "__main__":
    main()
