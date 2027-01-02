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
    g["adx"] = adx
    g["above200"] = (c > e200).where(e200.notna())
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



def portfolio_simulation(x: pd.DataFrame, strategy: str, target_pct: float, stop_mult: float = 1.5,
                         cost: float = 0.005, max_positions: int = 3, max_hold: int = 20,
                         slot_fraction: float | None = None) -> tuple[dict, pd.DataFrame]:
    """Cash/equity portfolio simulation with at most three equal-sized slots.

    Entry next session open; stop 1.5x signal-day ATR; fixed profit target;
    20-session time exit. If stop and target both trade intraday, stop wins.
    Intraday exits do not free a slot for a same-day new entry. Cost is split
    equally between entry and exit. Daily NAV is marked net of estimated exit cost.
    """
    need = ["isin", "date", "open", "high", "low", "close", strategy, "entry_open", "atr", "mom63"]
    d = x[need].copy().sort_values(["date", "isin"]).reset_index(drop=True)
    sig = d[d[strategy] & d.entry_open.notna() & d.atr.notna() & (d.entry_open > 0)].copy()
    next_dates = d.groupby("isin")["date"].shift(-1)
    sig["entry_date"] = next_dates.loc[sig.index]
    sig = sig.dropna(subset=["entry_date"])
    by_day = {day:g.sort_values(["mom63","isin"],ascending=[False,True])
              for day,g in sig.groupby("entry_date")}
    bars_by_day = {day:g.set_index("isin") for day,g in d.groupby("date")}
    days = sorted(bars_by_day)
    day_no = {day:i for i,day in enumerate(days)}
    cash = 1.0
    held = {}
    trades = []
    nav_rows = []
    cost_half = cost / 2.0

    def close_position(isin, pos, day, px, reason):
        nonlocal cash
        proceeds = pos["qty"] * float(px) * (1 - cost_half)
        cash += proceeds
        net_ret = proceeds / pos["allocation"] - 1
        trades.append({**pos, "exit_date":day, "exit_price":float(px),
                       "exit_reason":reason, "net_return_pct":net_ret*100})

    for day in days:
        exited_today = set()
        bars = bars_by_day[day]
        # Overnight gaps are known at the open and can free a slot before new entries.
        for isin in list(held):
            pos = held[isin]
            if isin not in bars.index:
                # If no new price print arrives for 20 market sessions, treat
                # the suspended/delisted holding as untradeable and write it off.
                if day_no[day] - pos["last_seen_idx"] >= max_hold:
                    close_position(isin,pos,day,0.0,"stale_writeoff"); del held[isin]
                continue
            bar = bars.loc[isin]
            if stop_mult > 0 and float(bar.open) <= pos["stop"]:
                close_position(isin,pos,day,float(bar.open),"gap_stop"); del held[isin]; exited_today.add(isin)
            elif target_pct > 0 and float(bar.open) >= pos["target"]:
                close_position(isin,pos,day,float(bar.open),"gap_target"); del held[isin]; exited_today.add(isin)

        nav_open = cash
        for isin,pos in held.items():
            mark = float(bars.loc[isin].open) if isin in bars.index else pos["last_close"]
            nav_open += pos["qty"] * mark * (1-cost_half)

        candidates = by_day.get(day)
        slot_allocation = nav_open * (slot_fraction if slot_fraction is not None else 1/max_positions)
        if candidates is not None:
            for _,sigrow in candidates.iterrows():
                isin = sigrow["isin"]
                if len(held) >= max_positions:
                    break
                if isin in held or isin in exited_today or isin not in bars.index or cash <= 0:
                    continue
                entry = float(bars.loc[isin].open)
                atr = float(sigrow.atr)
                if not np.isfinite(entry) or entry <= 0 or not np.isfinite(atr) or atr <= 0:
                    continue
                allocation = min(slot_allocation, cash)
                if allocation <= 0:
                    continue
                qty = allocation * (1-cost_half) / entry
                held[isin] = {"isin":isin,"signal_date":sigrow["date"],"entry_date":day,
                              "entry_price":entry,"stop":entry-stop_mult*atr if stop_mult > 0 else -np.inf,
                              "target":entry*(1+target_pct) if target_pct > 0 else np.inf,"mom63":float(sigrow["mom63"]),
                              "allocation":allocation,"qty":qty,"entry_idx":day_no[day],
                              "last_seen_idx":day_no[day],"last_close":entry}
                cash -= allocation

        # Intraday stops/targets; conservative stop-first handling of ambiguous bars.
        for isin in list(held):
            pos = held[isin]
            if isin not in bars.index:
                continue
            bar = bars.loc[isin]
            pos["last_seen_idx"] = day_no[day]
            stop_hit = stop_mult > 0 and float(bar.low) <= pos["stop"]
            target_hit = target_pct > 0 and float(bar.high) >= pos["target"]
            if stop_hit or target_hit:
                if stop_hit:
                    px = float(bar.open) if float(bar.open) < pos["stop"] else pos["stop"]
                    reason = "stop"
                else:
                    px = float(bar.open) if float(bar.open) > pos["target"] else pos["target"]
                    reason = "target"
                close_position(isin,pos,day,px,reason); del held[isin]
                continue
            age = day_no[day] - pos["entry_idx"]
            if age >= max_hold - 1:
                close_position(isin,pos,day,float(bar.close),"time"); del held[isin]

        nav = cash
        for isin,pos in held.items():
            if isin in bars.index:
                pos["last_close"] = float(bars.loc[isin].close)
            nav += pos["qty"] * pos["last_close"] * (1-cost_half)
        nav_rows.append({"date":day,"nav":nav,"open_positions":len(held)})

    # Liquidate open positions at final close for a fully realized comparison.
    if days:
        last_day = days[-1]; last_bars = bars_by_day[last_day]
        for isin in list(held):
            pos = held[isin]
            px = float(last_bars.loc[isin].close) if isin in last_bars.index else pos["last_close"]
            close_position(isin,pos,last_day,px,"end_of_test")
            del held[isin]
        if nav_rows:
            nav_rows[-1]["nav"] = cash
            nav_rows[-1]["open_positions"] = 0

    t = pd.DataFrame(trades)
    navdf = pd.DataFrame(nav_rows)
    if t.empty or navdf.empty:
        return {"strategy":strategy,"target_pct":target_pct*100,"trades":int(len(t))},t
    navdf["daily_return"] = navdf.nav.pct_change().fillna(0)
    peak = navdf.nav.cummax()
    dd = navdf.nav/peak - 1
    years = max(len(navdf)/252.0, 1/252.0)
    total_return = (float(navdf.nav.iloc[-1])-1)*100
    cagr = (float(navdf.nav.iloc[-1])**(1/years)-1)*100 if navdf.nav.iloc[-1] > 0 else -100.0
    wins = t.loc[t.net_return_pct>0,"net_return_pct"].sum()
    losses = -t.loc[t.net_return_pct<0,"net_return_pct"].sum()
    stats = {"strategy":strategy,"target_pct":target_pct*100,"stop_atr_multiple":stop_mult,
             "slot_fraction_pct":round((slot_fraction if slot_fraction is not None else 1/max_positions)*100,2),
             "max_positions":max_positions,
             "max_hold_sessions":max_hold,"cost_pct":cost*100,"trades":int(len(t)),
             "win_rate_pct":round(float((t.net_return_pct>0).mean()*100),2),
             "avg_trade_net_pct":round(float(t.net_return_pct.mean()),3),
             "median_trade_net_pct":round(float(t.net_return_pct.median()),3),
             "trade_profit_factor":round(float(wins/losses),3) if losses>0 else None,
             "portfolio_total_return_pct":round(total_return,2),
             "portfolio_cagr_pct":round(cagr,2),
             "portfolio_max_drawdown_pct":round(float(dd.min()*100),2),
             "avg_concurrent_positions":round(float(navdf.open_positions.mean()),2),
             "target_exit_pct":round(float(t.exit_reason.isin(["target","gap_target"]).mean()*100),2),
             "stop_exit_pct":round(float(t.exit_reason.isin(["stop","gap_stop"]).mean()*100),2),
             "time_or_eot_exit_pct":round(float(t.exit_reason.isin(["time","end_of_test"]).mean()*100),2),
             "stale_writeoff_pct":round(float((t.exit_reason=="stale_writeoff").mean()*100),2)}
    return stats,t

def load_raw_nse_history(repo_path: str, pit: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Load raw daily NSE OHLCV and backward-adjust historical splits/bonuses."""
    root = Path(repo_path)
    files = sorted((root / "NSE/RawDataOHLCV/parquet").glob("*.parquet"))
    if not files:
        raise RuntimeError(f"No monthly NSE Parquet files found under {root}")
    pit_isins = set(pit["isin"].astype(str).str.strip().str.upper())
    frames = []
    year_stats = {}
    for file in files:
        if file.stem < "2004-01":
            continue
        q = pd.read_parquet(file, columns=["SYMBOL", "SERIES", "DATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "ISIN"])
        q["ISIN"] = q["ISIN"].astype(str).str.strip().str.upper()
        q["SERIES"] = q["SERIES"].astype(str).str.strip().str.upper()
        yr = file.stem[:4]
        eq_mask = q["SERIES"] == "EQ"
        match_mask = eq_mask & q["ISIN"].isin(pit_isins)
        st = year_stats.setdefault(yr, {"raw_rows":0,"eq_rows":0,"pit_isin_match_rows":0})
        st["raw_rows"] += int(len(q)); st["eq_rows"] += int(eq_mask.sum())
        st["pit_isin_match_rows"] += int(match_mask.sum())
        q = q[match_mask]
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
        # Apply the adjustment to the pre-action security identifier. NSE may
        # issue a new ISIN on a split/bonus date, so prefer the last bar before
        # ex-date; use the first bar after only when no nearby pre-date bar exists.
        if pos > 0 and (ex_date - pd.Timestamp(dates[pos-1])).days <= 10:
            action_isin = str(g.iloc[pos-1]["isin"])
        elif pos < len(g) and (pd.Timestamp(dates[pos]) - ex_date).days <= 10:
            action_isin = str(g.iloc[pos]["isin"])
        else:
            continue
        resolved.append((action_isin, pd.Timestamp(ex_date), float(factor)))
    ev = pd.DataFrame(resolved, columns=["isin","ex_date","factor"]).drop_duplicates()
    for col in ["open","high","low","close","volume"]:
        data[col] = data[col].astype("float64")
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
             "matched_rows_by_year": year_stats,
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
    # Calculate indicators on each security's full available price history first.
    # PIT membership is applied only to signal/portfolio dates, not to warm-up bars.
    data = data.sort_values(["date", "isin"]).drop_duplicates(["isin", "date"], keep="last")
    groups = []
    for _, g in data.groupby("isin", sort=False):
        if len(g) >= 220:
            groups.append(indicators(g))
    if not groups:
        raise RuntimeError("No securities have enough history to calculate the live 200-day trend rule")
    x = pd.concat(groups, ignore_index=True)
    # Mark PIT eligibility but retain all bars so EMA warm-up and open positions
    # continue to use prices before/after a stock's index-membership spell.
    x["in_pit"] = False
    pit_end = pd.Timestamp(pit["pit_available_date"].max())
    for isin, g in x.groupby("isin", sort=False):
        m = spells[spells["isin"] == isin]
        if m.empty:
            continue
        dates = g["date"].to_numpy(dtype="datetime64[ns]")
        starts = m["spell_start"].to_numpy(dtype="datetime64[ns]")
        ends = m["spell_end"].to_numpy(dtype="datetime64[ns]")
        idx = np.searchsorted(starts, dates, side="right") - 1
        valid = idx >= 0
        keep = np.zeros(len(g), dtype=bool)
        keep[valid] = (dates[valid] < ends[idx[valid]]) & (dates[valid] <= np.datetime64(pit_end))
        x.loc[g.index, "in_pit"] = keep
    if not bool(x["in_pit"].any()):
        raise RuntimeError("No overlap between PIT ISINs and NSE EOD ISINs; inspect identifier mapping")
    for s in ["baseline", "adx20", "adx25", "volume12", "volume15", "baseline_adx20_vol12", "engulfing"]:
        x[s] = x[s] & x["in_pit"]
    # Same-day point-in-time breadth uses only eligible constituents with a valid EMA200.
    breadth = x.loc[x["in_pit"]].groupby("date")["above200"].mean()
    x["market_breadth"] = x["date"].map(breadth)
    x["baseline_breadth50"] = x["baseline"] & (x["market_breadth"] >= 0.50)
    x["adx25_breadth50"] = x["baseline"] & (x["adx"] > 25) & (x["market_breadth"] >= 0.50)
    x["adx25_breadth60"] = x["baseline"] & (x["adx"] > 25) & (x["market_breadth"] >= 0.60)
    strategies = ["baseline", "adx20", "adx25", "volume12", "volume15", "baseline_adx20_vol12", "engulfing", "baseline_breadth50", "adx25_breadth50", "adx25_breadth60"]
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
    # Chronological validation slices; 2022 onward is the untouched recent holdout.
    split_defs = {
        "development_2011_2017": ("2011-01-01", "2017-12-31"),
        "validation_2018_2021": ("2018-01-01", "2021-12-31"),
        "out_of_sample_2022_2026": ("2022-01-01", "2026-12-31"),
    }
    split_rows = []
    for split_name, (start, end) in split_defs.items():
        part = x[(x.date >= start) & (x.date <= end)]
        for s in strategies:
            rr = metrics(part, s, 20, 0.005)
            rr["period"] = split_name
            split_rows.append(rr)
    pd.DataFrame(split_rows).to_csv(outdir / "chronological_validation.csv", index=False)
    audit = {
        **source_audit,
        "price_rows_loaded_for_pit_isins": int(len(data)),
        "price_rows_after_pit_filter": int(x["in_pit"].sum()),
        "unique_isins": int(x.loc[x["in_pit"], "isin"].nunique()),
        "full_history_rows_for_pit_isins": int(len(x)),
        "signal_rows": {s: int(x[s].sum()) for s in strategies},
        "first_price_date": str(x.loc[x["in_pit"], "date"].min().date()),
        "last_price_date": str(x.loc[x["in_pit"], "date"].max().date()),
        "pit_first_available": str(pit.pit_available_date.min().date()),
        "pit_last_available": str(pit.pit_available_date.max().date()),
        "note": "Event study retains overlapping signals. Portfolio simulation uses next-open entries, up to 3 equal slots, 63-session momentum ranking, 20-session time exit, optional 3%/4% targets and ATR stops, stale write-off after 20 sessions without a price, and 0.5% costs; separate time-exit tests vary costs and slot sizing. Signals are eligible only through the last PIT membership availability date. Price returns exclude dividends and rights."
    }
    (outdir / "data_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    print(summary[(summary.horizon_sessions == 20) & (summary.round_trip_cost_pct == 0.5)].to_string(index=False))
    # Portfolio-level follow-up: max 3 concurrent positions, rank by the live
    # scanner's 63-session momentum, next-open entries, 1.5 ATR stop, 20-session
    # time exit, and conservative stop-first OHLC ambiguity.
    portfolio_rows = []
    # Compare time-only exits with a small pre-declared grid of fixed targets
    # and ATR stops; entries and 63-session momentum ranking remain unchanged.
    param_grid = [(0.0, 0.0)]  # final strict-PIT rerun: time-only baseline and signal variants
    for s in ["baseline", "adx25", "adx25_breadth60"]:
        for target, stop_mult in param_grid:
            st, trades = portfolio_simulation(x, s, target, stop_mult=stop_mult,
                                               cost=0.005, max_positions=3, max_hold=20)
            portfolio_rows.append(st)
            if not trades.empty:
                trades.to_csv(outdir / f"portfolio_trades_{s}_target{int(target*100)}_stop{stop_mult}.csv", index=False)
    pd.DataFrame(portfolio_rows).to_csv(outdir / "portfolio_summary.csv", index=False)
    # Run the same parameter grid on the recent untouched holdout separately.
    oos_x = x[x.date >= "2022-01-01"].copy()
    oos_rows = []
    for s in ["baseline", "adx25", "adx25_breadth60"]:
        for target, stop_mult in param_grid:
            st, trades = portfolio_simulation(oos_x, s, target, stop_mult=stop_mult,
                                               cost=0.005, max_positions=3, max_hold=20)
            st["period"] = "out_of_sample_2022_2026"
            oos_rows.append(st)
    pd.DataFrame(oos_rows).to_csv(outdir / "portfolio_oos_summary.csv", index=False)
    # Portfolio transaction-cost sensitivity for the baseline and leading candidate,
    # using the 20-session time exit (no fixed target or ATR stop).
    cost_rows = []
    for period_name, part in [("full_2011_2026", x), ("out_of_sample_2022_2026", oos_x)]:
        for s in ["baseline", "adx25_breadth60"]:
            for cost in (0.003, 0.005, 0.0075):
                st, _ = portfolio_simulation(part, s, 0.0, stop_mult=0.0,
                                              cost=cost, max_positions=3, max_hold=20)
                st["period"] = period_name
                cost_rows.append(st)
    pd.DataFrame(cost_rows).to_csv(outdir / "portfolio_cost_sensitivity.csv", index=False)
    # Position-sizing sensitivity for the leading candidate; 3 slots are retained
    # but each slot is capped below one-third of NAV to test drawdown control.
    sizing_rows = []
    for period_name, part in [("full_2011_2026", x), ("out_of_sample_2022_2026", oos_x)]:
        for fraction in (0.20, 0.25, 0.30, 1/3):
            st, _ = portfolio_simulation(part, "adx25_breadth60", 0.0, stop_mult=0.0,
                                          cost=0.005, max_positions=3, max_hold=20,
                                          slot_fraction=fraction)
            st["period"] = period_name
            sizing_rows.append(st)
    pd.DataFrame(sizing_rows).to_csv(outdir / "portfolio_sizing_sensitivity.csv", index=False)
    print("\\nPORTFOLIO TEST (3 positions):")
    print(pd.DataFrame(portfolio_rows).to_string(index=False))
    print("\\nOUT-OF-SAMPLE PORTFOLIO TEST:")
    print(pd.DataFrame(oos_rows).to_string(index=False))

if __name__ == "__main__":
    main()
