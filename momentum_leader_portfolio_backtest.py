"""Research-only weekly portfolio backtest for the live Momentum Monitor rules.

Uses current Nifty 200 constituents/current F&O eligibility for historical dates;
this introduces survivorship and constituent bias. No live scanner code is changed.
"""
from __future__ import annotations
import time
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import yfinance as yf
from universe import get_nifty200_stocks

OUT = Path("momentum_leader_results")
HISTORY_DAYS = 1900
REQUEST_DELAY_SECONDS = 1.0
YAHOO_PERIOD = "8y"
YAHOO_BATCH_SIZE = 20
TOP_LEADERS = 30
MAX_NEW_BUYS_WEEKLY = 2
ROUND_TRIP_COST_PCT = 0.25
IST = ZoneInfo("Asia/Kolkata")
VOLUME_FILTERS = {"NO_VOLUME_FILTER": 0.0, "ACCUMULATION_1_2X": 1.2, "ACCUMULATION_1_5X": 1.5}
EXIT_MODELS = ("CURRENT_RULE", "TWO_WEEKLY_CLOSES_BELOW_50DMA", "CLOSE_BELOW_200DMA", "SUPERTREND_10_2", "RANK_OUTSIDE_TOP30_2_WEEKS")
ENTRY_VARIANTS = {"TOP30_10PCT": (30, 0.10), "TOP15_10PCT": (15, 0.10), "TOP30_15PCT": (30, 0.15), "TOP30_NO_EXTENSION_CAP": (30, None)}
ENTRY_TRIGGER_VARIANTS = ("NO_EXTRA_TRIGGER", "EMA20_BULLISH_PULLBACK", "BREAKOUT_10D_VOL1.5", "BREAKOUT_20D_VOL1.2", "BREAKOUT_20D_VOL1.5", "BREAKOUT_20D_VOL2.0", "BREAKOUT_40D_VOL1.5")
COST_FACTOR = ROUND_TRIP_COST_PCT / 200.0


def prepare(candles: list[dict]) -> pd.DataFrame:
    d = pd.DataFrame(candles)
    if d.empty or "date" not in d:
        return pd.DataFrame()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    if d["date"].dt.tz is not None:
        d["date"] = d["date"].dt.tz_convert(IST).dt.tz_localize(None)
    for c in ("open", "high", "low", "close", "volume"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]
    d = d.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    if len(d) < 260:
        return pd.DataFrame()
    c, prev = d.close, d.close.shift(1)
    tr = pd.concat([d.high-d.low, (d.high-prev).abs(), (d.low-prev).abs()], axis=1).max(axis=1)
    d["ma20"] = c.rolling(20).mean()
    d["prior_high10"] = d.high.shift(1).rolling(10).max()
    d["prior_high20"] = d.high.shift(1).rolling(20).max()
    d["prior_high40"] = d.high.shift(1).rolling(40).max()
    # Compare breakout-day volume with the prior 20 completed sessions; exclude today to avoid dilution.
    d["avg_volume20"] = d.volume.shift(1).rolling(20).mean()
    d["ma50"] = c.rolling(50).mean()
    d["ma150"] = c.rolling(150).mean()
    d["ma200"] = c.rolling(200).mean()
    d["ma50_20ago"] = d.ma50.shift(20)
    d["ma200_20ago"] = d.ma200.shift(20)
    d["atr10"] = tr.ewm(alpha=1/10, adjust=False, min_periods=10).mean()
    mid = (d.high + d.low) / 2
    upper, lower = mid + 2*d.atr10, mid - 2*d.atr10
    fu, fl = upper.to_numpy(float).copy(), lower.to_numpy(float).copy()
    st = np.full(len(d), np.nan)
    start = int(d.atr10.first_valid_index()) if d.atr10.notna().any() else len(d)
    for i in range(start, len(d)):
        if i == start:
            st[i] = fl[i]
            continue
        fu[i] = upper.iloc[i] if upper.iloc[i] < fu[i-1] or c.iloc[i-1] > fu[i-1] else fu[i-1]
        fl[i] = lower.iloc[i] if lower.iloc[i] > fl[i-1] or c.iloc[i-1] < fl[i-1] else fl[i-1]
        if st[i-1] == fu[i-1]:
            st[i] = fu[i] if c.iloc[i] <= fu[i] else fl[i]
        else:
            st[i] = fl[i] if c.iloc[i] >= fl[i] else fu[i]
    d["supertrend"] = st
    up = (c > prev).astype(float) * d.volume
    down = (c < prev).astype(float) * d.volume
    up20, down20 = up.rolling(20).sum(), down.rolling(20).sum()
    d["up_down_volume_ratio"] = np.where(down20 > 0, up20/down20, np.where(up20 > 0, np.inf, np.nan))
    # Match the live Momentum Monitor exactly: Close > 50DMA > 150DMA > 200DMA,
    # with both 50DMA and 200DMA rising versus 20 sessions earlier.
    d["trend_ok"] = (c > d.ma50) & (d.ma50 > d.ma150) & (d.ma150 > d.ma200) & (d.ma50 > d.ma50_20ago) & (d.ma200 > d.ma200_20ago)
    d["current_sell"] = (c < d.ma200) | ((c < d.ma50) & (prev < d.ma50.shift(1)) & (d.ma50 <= d.ma50_20ago))
    return d


def monthly_rankings(data: dict[str, pd.DataFrame]) -> dict[pd.Period, dict[str, dict]]:
    rows = []
    for symbol, d in data.items():
        x = d[["date", "close"]].copy()
        x["period"] = x.date.dt.to_period("M")
        month = x.groupby("period").close.last()
        for period in month.index:
            if period-6 not in month.index or period-12 not in month.index:
                continue
            month_rows = x[x.period == period]
            anchor_date = month_rows.date.iloc[-1]
            hist = x[x.date <= anchor_date].close.astype(float)
            logret = np.log(hist/hist.shift(1)).dropna().tail(252)
            if len(logret) < 252:
                continue
            px, p6, p12 = float(month.loc[period]), float(month.loc[period-6]), float(month.loc[period-12])
            vol = float(logret.std(ddof=1)*np.sqrt(252))
            if min(px,p6,p12) <= 0 or not np.isfinite(vol) or vol <= 0:
                continue
            r6, r12 = px/p6-1, px/p12-1
            rows.append({"symbol":symbol,"period":period,"r6":r6,"r12":r12,"ra6":r6/vol,"ra12":r12/vol})
    frame = pd.DataFrame(rows)
    snapshots = {}
    if frame.empty:
        return snapshots
    for period, g in frame.groupby("period"):
        g = g.copy()
        for col in ("ra6", "ra12"):
            sd = g[col].std(ddof=0)
            g["z_"+col] = 0.0 if not np.isfinite(sd) or sd == 0 else (g[col]-g[col].mean())/sd
        z = .5*g.z_ra6 + .5*g.z_ra12
        g["score"] = np.where(z >= 0, 1+z, 1/(1-z))
        g = g.sort_values(["score","r12"], ascending=False)
        snapshots[period] = {r.symbol:{"rank":i+1,"r6":float(r.r6),"r12":float(r.r12)} for i,r in enumerate(g.itertuples())}
    return snapshots


def review_dates(all_dates: pd.DatetimeIndex) -> list[pd.Timestamp]:
    frame = pd.DataFrame({"date": all_dates})
    frame["week"] = frame.date.dt.to_period("W-FRI")
    return frame.groupby("week").date.max().tolist()


def make_weekly_rows(data: dict[str,pd.DataFrame], snapshots: dict) -> tuple[list, dict]:
    date_set = sorted(set().union(*[set(pd.to_datetime(d.date)) for d in data.values()]))
    dates = pd.DatetimeIndex(date_set)
    reviews = review_dates(dates)
    lookup = {s:{pd.Timestamp(r.date):i for i,r in d.iterrows()} for s,d in data.items()}
    rows_by_date = {}
    for review in reviews:
        anchor = pd.Timestamp(review).to_period("M") - 1
        rank_map = snapshots.get(anchor, {})
        current = {}
        for sym, d in data.items():
            i = lookup[sym].get(pd.Timestamp(review))
            if i is None or i < 220:
                continue
            r = d.iloc[i]
            leader = rank_map.get(sym)
            current[sym] = {"i":i,"close":float(r.close),"ma20":float(r.ma20),"ma50":float(r.ma50),
                "ma200":float(r.ma200),"ma50_20ago":float(r.ma50_20ago),
                "ma200_20ago":float(r.ma200_20ago),"trend_ok":bool(r.trend_ok),
                "st":float(r.supertrend) if pd.notna(r.supertrend) else np.nan,
                "vol_ratio":float(r.up_down_volume_ratio) if pd.notna(r.up_down_volume_ratio) else np.nan,
                "open":float(r.open), "low":float(r.low), "volume":float(r.volume),
                "prior_high10":float(r.prior_high10) if pd.notna(r.prior_high10) else np.nan,
                "prior_high20":float(r.prior_high20) if pd.notna(r.prior_high20) else np.nan,
                "prior_high40":float(r.prior_high40) if pd.notna(r.prior_high40) else np.nan,
                "avg_volume20":float(r.avg_volume20) if pd.notna(r.avg_volume20) else np.nan,
                "current_sell":bool(r.current_sell),"rank":leader["rank"] if leader else 9999,
                "r6":leader["r6"] if leader else np.nan,"r12":leader["r12"] if leader else np.nan}
        rows_by_date[pd.Timestamp(review)] = current
    return reviews, rows_by_date


def simulate_portfolio(data, reviews, weekly, volume_filter, exit_model, entry_rank_limit=TOP_LEADERS, max_entry_extension_pct=0.10, entry_trigger="NO_EXTRA_TRIGGER"):
    """Unlimited concurrent positions; up to two new qualifying names each weekly review."""
    positions, completed, review_below50, review_outside = {}, [], {}, {}
    all_dates = sorted(set().union(*[set(pd.to_datetime(d.date)) for d in data.values()]))
    next_date = {pd.Timestamp(all_dates[i]):pd.Timestamp(all_dates[i+1]) for i in range(len(all_dates)-1)}
    row_lookup = {s:{pd.Timestamp(r.date):r for r in d.itertuples(index=False)} for s,d in data.items()}
    session_index = {s:{pd.Timestamp(dt):i for i,dt in enumerate(pd.to_datetime(d.date))} for s,d in data.items()}
    for review in reviews:
        current = weekly.get(pd.Timestamp(review), {})
        execution_date = next_date.get(pd.Timestamp(review))
        if execution_date is None:
            continue
        for sym in list(positions):
            x = current.get(sym)
            if x is None:
                continue
            below50 = x["close"] < x["ma50"]
            review_below50[sym] = review_below50.get(sym,0)+1 if below50 else 0
            outside = x["rank"] > TOP_LEADERS
            review_outside[sym] = review_outside.get(sym,0)+1 if outside else 0
            exit_now, reason = False, ""
            if exit_model == "CURRENT_RULE":
                exit_now, reason = x["current_sell"], "CURRENT_RULE"
            elif exit_model == "TWO_WEEKLY_CLOSES_BELOW_50DMA":
                exit_now, reason = review_below50[sym] >= 2, "TWO_WEEKLY_CLOSES_BELOW_50DMA"
            elif exit_model == "CLOSE_BELOW_200DMA":
                exit_now, reason = x["close"] < x["ma200"], "CLOSE_BELOW_200DMA"
            elif exit_model == "SUPERTREND_10_2":
                exit_now, reason = np.isfinite(x["st"]) and x["close"] < x["st"], "SUPERTREND_10_2"
            elif exit_model == "RANK_OUTSIDE_TOP30_2_WEEKS":
                exit_now, reason = review_outside[sym] >= 2, "RANK_OUTSIDE_TOP30_2_WEEKS"
            if exit_now:
                bar = row_lookup[sym].get(execution_date)
                if bar is None:
                    continue
                exit_px = float(bar.open)
                pos = positions.pop(sym)
                gross = (exit_px/pos["entry"]-1)*100
                completed.append({"Symbol":sym,"Entry Date":pos["entry_date"],"Exit Date":execution_date,
                    "Entry Price":pos["entry"],"Exit Price":exit_px,"Gross Return %":gross,
                    "Net Return %":gross-ROUND_TRIP_COST_PCT,"Holding Sessions":session_index[sym][pd.Timestamp(execution_date)]-session_index[sym][pos["entry_date"]]+1,
                    "Exit Reason":reason,"Volume Filter":volume_filter,"Exit Model":exit_model,
                    "Rank at Entry":pos["rank"],"Accumulation Ratio at Entry":pos["vol_ratio"],
                    "Entry Trigger":entry_trigger})
        for sym in positions:
            positions[sym]["sessions"] += 5
        candidates = []
        for sym,x in current.items():
            if sym in positions or x["rank"] > entry_rank_limit or not x["trend_ok"]:
                continue
            extension_ok = (max_entry_extension_pct is None or
                            (x["ma20"] > 0 and x["close"] <= (1.0 + max_entry_extension_pct) * x["ma20"]))
            if not (x["r6"] > 0 and x["r12"] > 0 and extension_ok):
                continue
            if entry_trigger == "EMA20_BULLISH_PULLBACK":
                trigger_ok = (x["ma20"] > 0 and x["low"] <= x["ma20"] * 1.01
                              and x["close"] >= x["ma20"] and x["close"] > x["open"]
                              and x["close"] <= x["ma20"] * 1.03)
                if not trigger_ok:
                    continue
            elif entry_trigger.startswith("BREAKOUT_"):
                parts = entry_trigger.split("_")
                lookback = int(parts[1][:-1])
                volume_multiple = float(parts[2].replace("VOL", ""))
                prior_high = x[f"prior_high{lookback}"]
                trigger_ok = (np.isfinite(prior_high) and x["close"] > prior_high
                              and np.isfinite(x["avg_volume20"]) and x["avg_volume20"] > 0
                              and x["volume"] >= volume_multiple * x["avg_volume20"])
                if not trigger_ok:
                    continue
            elif entry_trigger != "NO_EXTRA_TRIGGER":
                raise ValueError(f"Unknown entry trigger: {entry_trigger}")
            if volume_filter > 0 and (not np.isfinite(x["vol_ratio"]) or x["vol_ratio"] < volume_filter):
                continue
            candidates.append((x["rank"],sym,x))
        candidates.sort(key=lambda z:z[0])
        for rank,sym,x in candidates[:MAX_NEW_BUYS_WEEKLY]:
            bar = row_lookup[sym].get(execution_date)
            if bar is None or not np.isfinite(float(bar.open)) or float(bar.open) <= 0:
                continue
            positions[sym] = {"entry_date":execution_date,"entry":float(bar.open),"rank":rank,
                "vol_ratio":x["vol_ratio"],"sessions":1}
    for sym,pos in positions.items():
        last = data[sym].iloc[-1]
        exit_px = float(last.close)
        gross = (exit_px/pos["entry"]-1)*100
        completed.append({"Symbol":sym,"Entry Date":pos["entry_date"],"Exit Date":pd.Timestamp(last.date),
            "Entry Price":pos["entry"],"Exit Price":exit_px,"Gross Return %":gross,
            "Net Return %":gross-ROUND_TRIP_COST_PCT,"Holding Sessions":pos["sessions"],
            "Exit Reason":"END_OF_TEST_OPEN","Volume Filter":volume_filter,"Exit Model":exit_model,
            "Rank at Entry":pos["rank"],"Accumulation Ratio at Entry":pos["vol_ratio"],
            "Entry Trigger":entry_trigger})
    return pd.DataFrame(completed)


def summarize(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    rows=[]
    group_cols = ["Volume Filter", "Exit Model"]
    if "Entry Variant" in trades.columns:
        group_cols.append("Entry Variant")
    if "Entry Trigger" in trades.columns:
        group_cols.append("Entry Trigger")
    for keys,g in trades.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_map = dict(zip(group_cols, keys))
        vf, em = key_map["Volume Filter"], key_map["Exit Model"]
        entry_variant = key_map.get("Entry Variant", "TOP30_10PCT")
        entry_trigger = key_map.get("Entry Trigger", "NO_EXTRA_TRIGGER")
        r=g["Net Return %"].astype(float); wins=r[r>0]; losses=r[r<0]
        eq=(1+r/100).cumprod(); dd=(eq/eq.cummax()-1)*100
        rows.append({"Volume Filter":vf,"Exit Model":em,"Entry Variant":entry_variant,"Entry Trigger":entry_trigger,"Closed + Open Trades":len(g),
            "Win Rate %":(r>0).mean()*100,"Average Net Return %":r.mean(),"Median Net Return %":r.median(),
            "Profit Factor":wins.sum()/abs(losses.sum()) if len(losses) else np.inf,
            "Average Holding Sessions":g["Holding Sessions"].mean(),
            "Trade-sequence Max Drawdown %":dd.min(),"Average Rank at Entry":g["Rank at Entry"].mean(),
            "Open at Test End":int((g["Exit Reason"]=="END_OF_TEST_OPEN").sum())})
    return pd.DataFrame(rows).sort_values(["Volume Filter","Exit Model","Entry Variant"])



def portfolio_performance(data: dict[str, pd.DataFrame], trades: pd.DataFrame,
                          benchmark: pd.DataFrame | None = None) -> tuple[dict, pd.DataFrame]:
    """Equal-cash-contribution portfolio; proceeds remain as zero-interest cash.

    Each entry receives one unit of capital. New contributions are treated as
    external flows when calculating daily time-weighted returns. Open positions
    are marked to daily close; exits occur at the recorded next-session open.
    """
    if trades.empty:
        return {}, pd.DataFrame()
    dates = sorted(set().union(*[set(pd.to_datetime(d.date)) for d in data.values()]))
    dates = pd.DatetimeIndex(dates)
    close_lookup = {sym: d.set_index(pd.to_datetime(d.date)).close.astype(float).reindex(dates).ffill().to_dict() for sym,d in data.items()}
    entries, exits = {}, {}
    for _, row in trades.iterrows():
        entries.setdefault(pd.Timestamp(row["Entry Date"]), []).append(row)
        if row["Exit Reason"] != "END_OF_TEST_OPEN":
            exits.setdefault(pd.Timestamp(row["Exit Date"]), []).append(row)
    cash, holdings = 0.0, {}
    previous_equity = 0.0
    twr_index = 1.0
    curve = []
    for date in dates:
        contribution = 0.0
        for row in exits.get(date, []):
            sym = row["Symbol"]
            shares = holdings.pop(sym, 0.0)
            cash += shares * float(row["Exit Price"]) * (1.0 - COST_FACTOR)
        for row in entries.get(date, []):
            sym = row["Symbol"]
            entry_px = float(row["Entry Price"])
            if entry_px > 0:
                contribution += 1.0
                cash += 1.0
                holdings[sym] = holdings.get(sym, 0.0) + ((1.0 - COST_FACTOR) / entry_px)
                cash -= 1.0
        market_value = sum(shares * close_lookup[sym][date] * (1.0 - COST_FACTOR)
                           for sym, shares in holdings.items()
                           if sym in close_lookup and np.isfinite(close_lookup[sym][date]))
        equity = cash + market_value
        if previous_equity > 0:
            daily_return = equity / (previous_equity + contribution) - 1.0
            twr_index *= (1.0 + daily_return)
        else:
            daily_return = 0.0
        curve.append({"Date": date, "Portfolio Equity per 1-unit Entry": equity,
                      "New Contributions": contribution, "Daily TWR %": daily_return*100,
                      "TWR Growth Index": twr_index})
        previous_equity = equity
    curve_df = pd.DataFrame(curve)
    if curve_df.empty:
        return {}, curve_df
    peak = curve_df["TWR Growth Index"].cummax()
    dd = (curve_df["TWR Growth Index"] / peak - 1.0) * 100
    years = max((curve_df["Date"].iloc[-1] - curve_df["Date"].iloc[0]).days / 365.25, 1/365.25)
    growth = float(curve_df["TWR Growth Index"].iloc[-1])
    metrics = {
        "Portfolio TWR Return %": (growth-1)*100,
        "Portfolio CAGR %": (growth**(1/years)-1)*100 if growth > 0 else np.nan,
        "Portfolio Max Drawdown %": float(dd.min()),
        "Total Capital Contributions": float(curve_df["New Contributions"].sum()),
        "Ending Portfolio Equity": float(curve_df["Portfolio Equity per 1-unit Entry"].iloc[-1]),
        "Backtest Years": years,
    }
    if benchmark is not None and not benchmark.empty:
        b = benchmark.dropna(subset=["open","close"]).copy().sort_values("date")
        b["date"] = pd.to_datetime(b["date"])
        b_open = dict(zip(b.date, b.open.astype(float)))
        b_close = dict(zip(b.date, b.close.astype(float)))
        units, b_equity, b_prev, b_twr = 0.0, 0.0, 0.0, 1.0
        bcurve=[]
        for date in dates:
            add = 0.0
            if date in entries and date in b_open and b_open[date] > 0:
                add = float(len(entries[date]))
                units += add / b_open[date]
            if date in b_close:
                b_equity = units * b_close[date]
            if b_prev > 0:
                br = b_equity / (b_prev + add) - 1.0
                b_twr *= 1+br
            else:
                br = 0.0
            bcurve.append({"Date":date,"Benchmark TWR Growth Index":b_twr})
            b_prev=b_equity
        if bcurve:
            bi = pd.DataFrame(bcurve)["Benchmark TWR Growth Index"]
            bdd = (bi/bi.cummax()-1)*100
            metrics["Benchmark TWR Return %"] = (float(bi.iloc[-1])-1)*100
            metrics["Benchmark Max Drawdown %"] = float(bdd.min())
            metrics["Benchmark"] = "Yahoo Finance ^CNX200 (if available)"
            curve_df["Benchmark TWR Growth Index"] = bi.to_numpy()
    return metrics, curve_df


def download_yahoo_history(symbols: list[str]) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Download split/dividend-adjusted daily OHLCV from Yahoo Finance in small batches."""
    data, errors = {}, []
    tickers = [f"{s}.NS" for s in symbols]
    for start in range(0, len(tickers), YAHOO_BATCH_SIZE):
        batch = tickers[start:start + YAHOO_BATCH_SIZE]
        try:
            raw = yf.download(
                tickers=batch, period=YAHOO_PERIOD, interval="1d",
                auto_adjust=True, group_by="ticker", threads=False,
                progress=False, timeout=45
            )
            for ticker in batch:
                symbol = ticker[:-3]
                try:
                    if isinstance(raw.columns, pd.MultiIndex):
                        if ticker not in raw.columns.get_level_values(0):
                            raise ValueError("Ticker missing from Yahoo batch response")
                        frame = raw[ticker].copy()
                    else:
                        if len(batch) != 1:
                            raise ValueError("Unexpected single-level Yahoo response")
                        frame = raw.copy()
                    frame = frame.rename(columns={
                        "Open":"open", "High":"high", "Low":"low",
                        "Close":"close", "Volume":"volume"
                    }).reset_index()
                    date_col = "Date" if "Date" in frame.columns else "Datetime"
                    frame = frame.rename(columns={date_col:"date"})
                    frame = frame[["date","open","high","low","close","volume"]]
                    frame = frame.dropna(subset=["date","open","high","low","close"])
                    d = prepare(frame.to_dict("records"))
                    if d.empty:
                        errors.append({"Symbol":symbol,"Error":"Yahoo returned insufficient valid daily history"})
                    else:
                        cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=HISTORY_DAYS + 300)
                        d = d[d.date >= cutoff].reset_index(drop=True)
                        data[symbol] = d
                except Exception as exc:
                    errors.append({"Symbol":symbol,"Error":str(exc)})
            print(f"Yahoo batch {start + 1}-{min(start + len(batch), len(tickers))}/{len(tickers)}; usable={len(data)}; errors={len(errors)}")
        except Exception as exc:
            for ticker in batch:
                errors.append({"Symbol":ticker[:-3],"Error":f"Yahoo batch download failed: {exc}"})
        if start + YAHOO_BATCH_SIZE < len(tickers):
            time.sleep(REQUEST_DELAY_SECONDS)
    return data, errors


def main():
    OUT.mkdir(exist_ok=True)
    symbols = get_nifty200_stocks()
    data, errors = download_yahoo_history(symbols)
    if len(data)<150:
        raise RuntimeError(f"Only {len(data)} symbols have usable Yahoo data; refusing an unreliable cross-sectional test")
    snapshots=monthly_rankings(data)
    reviews,weekly=make_weekly_rows(data,snapshots)
    benchmark = pd.DataFrame()
    try:
        raw_bm = yf.download("^CNX200", period=YAHOO_PERIOD, interval="1d", auto_adjust=True, progress=False, threads=False, timeout=45)
        if not raw_bm.empty:
            if isinstance(raw_bm.columns, pd.MultiIndex):
                raw_bm.columns = raw_bm.columns.get_level_values(0)
            benchmark = raw_bm.rename(columns={"Open":"open","Close":"close"}).reset_index()
            date_col = "Date" if "Date" in benchmark.columns else "Datetime"
            benchmark = benchmark.rename(columns={date_col:"date"})[["date","open","close"]].dropna()
            benchmark["date"] = pd.to_datetime(benchmark["date"]).dt.tz_localize(None) if getattr(benchmark["date"].dt, "tz", None) is not None else pd.to_datetime(benchmark["date"])
        print(f"Nifty 200 benchmark rows: {len(benchmark)}")
    except Exception as exc:
        print(f"WARNING: Nifty 200 benchmark download unavailable: {exc}")
    all_trades=[]
    portfolio_rows=[]
    curves=[]
    for vf,threshold in VOLUME_FILTERS.items():
        for em in EXIT_MODELS:
            t=simulate_portfolio(data,reviews,weekly,threshold,em)
            if not t.empty:
                t["Volume Filter"] = vf
                t["Entry Variant"] = "TOP30_10PCT"
                all_trades.append(t)
                metrics, curve = portfolio_performance(data, t, benchmark if not benchmark.empty else None)
                portfolio_rows.append({"Volume Filter":vf,"Exit Model":em,**metrics})
                if not curve.empty:
                    curve.insert(0,"Exit Model",em); curve.insert(0,"Volume Filter",vf); curves.append(curve)
            print(f"Simulated {vf} / {em}: {len(t)} trades")
    # Compare daily entry triggers on the leading Top-15/10% setup.
    # Hold the volume proxy (1.2x) and 200-DMA exit constant to isolate trigger impact.
    for trigger in ENTRY_TRIGGER_VARIANTS:
        t = simulate_portfolio(data, reviews, weekly, VOLUME_FILTERS["ACCUMULATION_1_2X"],
                               "CLOSE_BELOW_200DMA", entry_rank_limit=15,
                               max_entry_extension_pct=0.10, entry_trigger=trigger)
        if t.empty:
            print(f"Entry trigger comparison {trigger}: 0 trades")
            continue
        t["Volume Filter"] = "ACCUMULATION_1_2X"
        t["Entry Variant"] = "TOP15_10PCT"
        all_trades.append(t)
        metrics, curve = portfolio_performance(data, t, benchmark if not benchmark.empty else None)
        portfolio_rows.append({"Volume Filter":"ACCUMULATION_1_2X","Exit Model":"CLOSE_BELOW_200DMA",
                               "Entry Variant":"TOP15_10PCT","Entry Trigger":trigger,**metrics})
        if not curve.empty:
            curve.insert(0,"Entry Trigger",trigger); curve.insert(0,"Entry Variant","TOP15_10PCT")
            curve.insert(0,"Exit Model","CLOSE_BELOW_200DMA"); curve.insert(0,"Volume Filter","ACCUMULATION_1_2X")
            curves.append(curve)
        print(f"Entry trigger comparison {trigger}: {len(t)} trades")
    trades=pd.concat(all_trades,ignore_index=True) if all_trades else pd.DataFrame()
    summary=summarize(trades) if not trades.empty else pd.DataFrame()
    if not trades.empty:
        trades.to_csv(OUT/"trades.csv",index=False)
    summary.to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(portfolio_rows).to_csv(OUT/"portfolio_metrics.csv",index=False)
    if curves:
        pd.concat(curves,ignore_index=True).to_csv(OUT/"portfolio_equity_curves.csv",index=False)
    pd.DataFrame(errors).to_csv(OUT/"data_errors.csv",index=False)
    (OUT/"methodology.txt").write_text(
        "WEEKLY MOMENTUM LEADER PORTFOLIO TEST — RESEARCH ONLY\n"
        "Universe: today's Nifty 200 constituents, applied to all historical dates. This creates survivorship and constituent bias and is not point-in-time membership.\n"
        "History: Yahoo Finance daily OHLCV with auto-adjusted prices; up to 1900 calendar days plus indicator warm-up. Cross-sectional monthly ranking uses month-end 6M and 12M returns divided by annualised 252-session log-return volatility; 50/50 z-score combination, as in live Momentum Monitor. On each weekly Friday/last-session review, ranking is the most recently completed calendar month; trend and entry checks use that review's completed daily candle.\n"
        "Trend filter matches live scanner: close > 50DMA > 150DMA > 200DMA, with 50DMA and 200DMA rising versus 20 sessions earlier. Baseline entry: up to two highest-ranked eligible stocks each week, rank <=30, positive 6M/12M momentum, and close no more than 10% above 20DMA. Entry variants compare Top 15/10%, Top 30/15%, and Top 30/no extension cap. Trigger comparison uses Top 15/10%, accumulation proxy >=1.2, and close below 200DMA exit: no extra trigger; EMA20 bullish pullback; or close above prior 10/20/40-session high with breakout-day volume >=1.2x/1.5x/2.0x the prior 20-session average volume (excluding the breakout day). Entry is next available session open. Unlimited concurrent holdings; existing holdings remain until their selected weekly exit rule.\n"
        "Volume test: NO_VOLUME_FILTER, or 20-session up-day volume divided by down-day volume >=1.2 or >=1.5. This is a test variable, not a live rule.\n"
        "Exits, evaluated at weekly review and executed next session open: CURRENT_RULE (close below 200DMA OR two consecutive daily closes below 50DMA while 50DMA is not rising); TWO_WEEKLY_CLOSES_BELOW_50DMA; CLOSE_BELOW_200DMA; close below Supertrend(10,2); or rank outside top 30 for two consecutive weekly reviews.\n"
        f"Costs: estimated 0.25 percentage points round-trip per trade, applied half on entry and half on exit; open positions are marked net of estimated exit-side cost. No slippage, taxes, liquidity or position sizing. Up to two new positions each week means concurrent exposure can grow without a capital cap. Portfolio metrics use one equal cash contribution per entry, retain exit proceeds as zero-interest cash, mark open holdings daily to close, and calculate daily time-weighted returns after external contributions. The Nifty 200 benchmark receives the same contribution amounts on the same dates and buys at the next-session open. Portfolio drawdown is calculated from the TWR growth curve; summary drawdown remains a separate trade-sequence statistic. Results include open positions marked to last close.\n"
        "Limitations: no point-in-time historical index constituents; current Nifty 200 membership is backfilled. Yahoo adjusted prices/volume may differ from official NSE or broker data, and downloads may contain missing symbols. Weekly decisions are simulated on historical daily bars. Results are hypothesis-generating, not proof of future returns.\n",
        encoding="utf-8")
    print("\nSUMMARY\n",summary.to_string(index=False) if not summary.empty else "No trades generated")
    print("Data errors:",len(errors),"of",len(symbols),"symbols")
    print("Results directory:",OUT.resolve())

if __name__=="__main__":
    main()
