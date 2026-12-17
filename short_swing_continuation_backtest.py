"""Research-only short-swing momentum continuation test.

Uses the latest 200-stock historical audit artifact. This does not modify
any production scanner. Signals: rising EMA trend, tight prior 5-session
range, 10-session high breakout, volume confirmation and 20-session
relative strength versus the equal-weighted available-universe proxy.
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path("historical_data_audit_results")
OUT = Path("short_swing_continuation_results")
COST_PCT = 0.25                 # round-trip percentage points
ATR_STOP = 1.5
T1_R = 1.5                      # sell half at +1.5R
MAX_HOLD = 20
MIN_ROWS = 260
DEV_START, OOS_START = "2022-01-01", "2025-01-01"


def load_data():
    frames = {}
    for path in sorted(DATA.glob("*_daily_history.csv")):
        sym = path.name.replace("_daily_history.csv", "")
        try:
            d = pd.read_csv(path)
            cols = {c.lower(): c for c in d.columns}
            required = ["date", "open", "high", "low", "close", "volume"]
            if any(c not in cols for c in required):
                continue
            d = d.rename(columns={cols[c]: c for c in required})
            d["date"] = pd.to_datetime(d["date"], errors="coerce")
            d = d.dropna(subset=["date"]).sort_values("date")
            d = d.drop_duplicates("date", keep="last").set_index("date")
            for c in ["open", "high", "low", "close", "volume"]:
                d[c] = pd.to_numeric(d[c], errors="coerce")
            d = d.dropna(subset=["open", "high", "low", "close", "volume"])
            d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]
            if len(d) >= MIN_ROWS:
                frames[sym] = d
        except Exception as exc:
            print(f"SKIP {sym}: {exc}")
    return frames


def indicators(frames):
    # Equal-weighted available-stock daily return is a transparent,
    # survivorship-biased Nifty-200 universe proxy, not the official index.
    returns = pd.concat({s: d.close.pct_change() for s, d in frames.items()}, axis=1)
    market_ret = returns.mean(axis=1, skipna=True)
    market_close = (1 + market_ret.fillna(0)).cumprod()
    market_r20 = market_close / market_close.shift(20) - 1
    prepared = {}
    for sym, raw in frames.items():
        d = raw.copy()
        prev = d.close.shift(1)
        tr = pd.concat([d.high-d.low, (d.high-prev).abs(), (d.low-prev).abs()], axis=1).max(axis=1)
        d["atr"] = tr.rolling(14).mean()
        d["ema10"] = d.close.ewm(span=10, adjust=False).mean()
        d["ema20"] = d.close.ewm(span=20, adjust=False).mean()
        d["ema50"] = d.close.ewm(span=50, adjust=False).mean()
        d["prior_high10"] = d.high.shift(1).rolling(10).max()
        d["prior_vol20"] = d.volume.shift(1).rolling(20).mean()
        d["prior_tight_high5"] = d.high.shift(1).rolling(5).max()
        d["prior_tight_low5"] = d.low.shift(1).rolling(5).min()
        d["r20"] = d.close / d.close.shift(20) - 1
        d["market_r20"] = market_r20.reindex(d.index)
        d["market_proxy_close"] = market_close.reindex(d.index)
        d["signal"] = (
            (d.close > d.ema20) & (d.ema20 > d.ema50) &
            (d.ema50 > d.ema50.shift(10)) &
            (d.prior_tight_high5 / d.prior_tight_low5 - 1 <= 0.08) &
            (d.close > d.prior_high10) &
            (d.prior_vol20 > 0) & (d.volume >= 1.5 * d.prior_vol20) &
            (d.r20 > d.market_r20)
        )
        prepared[sym] = d
    return prepared


def simulate(sym, d, i, model):
    en = i + 1
    if en >= len(d):
        return None
    entry = float(d.iloc[en].open)
    atr = float(d.iloc[i].atr)
    if not np.isfinite(atr) or atr <= 0 or entry <= 0:
        return None
    stop = entry - ATR_STOP * atr
    if stop <= 0:
        return None
    risk = entry - stop
    target = entry + T1_R * risk
    end_limit = min(en + MAX_HOLD - 1, len(d) - 1)
    rem, realized, t1 = 1.0, 0.0, False
    exit_reason, exit_price, end = "TIME_20", float(d.iloc[end_limit].close), end_limit
    for j in range(en, end_limit + 1):
        b = d.iloc[j]
        op, lo, hi = float(b.open), float(b.low), float(b.high)
        active_stop = max(stop, entry) if t1 else stop
        # Conservative gap/stop check first when target and stop both occur.
        if op <= active_stop or lo <= active_stop:
            px = op if op <= active_stop else active_stop
            realized += rem * (px - entry)
            rem, exit_price, end = 0.0, px, j
            exit_reason = "BREAKEVEN_GAP" if t1 and op <= active_stop else ("BREAKEVEN" if t1 else ("STOP_GAP" if op <= active_stop else "STOP"))
            break
        if not t1 and hi >= target:
            if model == "PARTIAL_RUNNER":
                realized += 0.5 * (target - entry)
                rem, t1, stop = 0.5, True, entry
            else:
                # Fixed-horizon model ignores profit target; it is a pure benchmark.
                pass
        if model == "PARTIAL_RUNNER" and t1 and j >= en + 1:
            # Two completed closes below EMA10 trigger exit at today's open.
            prior = d.iloc[j-2:j] if j >= en + 2 else None
            if prior is not None and len(prior) == 2 and bool((prior.close < prior.ema10).all()):
                realized += rem * (op - entry)
                rem, exit_price, end = 0.0, op, j
                exit_reason = "EMA10_2CLOSE"
                break
    if rem > 0:
        exit_price = float(d.iloc[end].close)
        realized += rem * (exit_price - entry)
    gross_pct = realized / entry * 100
    net_pct = gross_pct - COST_PCT
    return {
        "Symbol": sym, "Model": model, "Signal Date": d.index[i],
        "Entry Date": d.index[en], "Exit Date": d.index[end],
        "Entry": entry, "Initial Stop": stop, "T1 Price": target,
        "T1 Hit": bool(t1), "Exit Price": exit_price, "Exit Reason": exit_reason,
        "Holding Sessions": end-en+1, "Gross Return %": gross_pct,
        "Net Return %": net_pct,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frames = load_data()
    print(f"Loaded {len(frames)} stocks with >= {MIN_ROWS} daily candles")
    if len(frames) < 150:
        raise RuntimeError(f"Need at least 150 usable stock files; found {len(frames)}")
    data = indicators(frames)
    trades = []
    for sym, d in data.items():
        sig_idx = np.flatnonzero(d.signal.fillna(False).to_numpy())
        last_exit = -1
        for i in sig_idx:
            # One open position per symbol at a time, no overlapping trades.
            if i <= last_exit:
                continue
            for model in ["FIXED_5", "FIXED_10", "FIXED_20", "PARTIAL_RUNNER"]:
                horizon = {"FIXED_5": 5, "FIXED_10": 10, "FIXED_20": 20}.get(model)
                if horizon:
                    en = i + 1
                    if en >= len(d): continue
                    ex = min(en+horizon-1, len(d)-1)
                    entry = float(d.iloc[en].open)
                    if entry <= 0: continue
                    # Fixed horizon is benchmarked with the same 1.5 ATR initial stop.
                    stop = entry - ATR_STOP * float(d.iloc[i].atr)
                    rem, gross, reason, end, px = 1.0, 0.0, "TIME", ex, float(d.iloc[ex].close)
                    for j in range(en, ex+1):
                        bar=d.iloc[j]; op,lo=float(bar.open),float(bar.low)
                        if op <= stop or lo <= stop:
                            px=op if op<=stop else stop
                            gross=(px-entry)/entry*100
                            reason="STOP_GAP" if op<=stop else "STOP"
                            end=j
                            break
                    else:
                        gross=(px-entry)/entry*100
                    trades.append({"Symbol":sym,"Model":model,"Signal Date":d.index[i],"Entry Date":d.index[en],"Exit Date":d.index[end],"Entry":entry,"Initial Stop":stop,"T1 Price":entry+T1_R*(entry-stop),"T1 Hit":False,"Exit Price":px,"Exit Reason":reason,"Holding Sessions":end-en+1,"Gross Return %":gross,"Net Return %":gross-COST_PCT})
                else:
                    t=simulate(sym,d,i,model)
                    if t: trades.append(t)
            # advance past the longest 20-session test window to avoid repeated signal overlap
            last_exit = min(i+MAX_HOLD, len(d)-1)
    if not trades:
        raise RuntimeError("No qualifying trades generated")
    t=pd.DataFrame(trades)
    t["Year"]=pd.to_datetime(t["Entry Date"]).dt.year
    t["Period"]=np.where(pd.to_datetime(t["Entry Date"]) < pd.Timestamp(OOS_START),"DEVELOPMENT_2022_2024","OOS_2025_2026")
    t.to_csv(OUT/"trades.csv",index=False)
    rows=[]
    for keys,g in t.groupby(["Model","Period"],dropna=False):
        r=g["Net Return %"]; wins=r[r>0]; losses=r[r<0]
        rows.append({"Model":keys[0],"Period":keys[1],"Trades":len(g),"Win Rate %":round((r>0).mean()*100,2),"Avg Net %":round(r.mean(),3),"Median Net %":round(r.median(),3),"Profit Factor":round(wins.sum()/abs(losses.sum()),3) if len(losses) else np.inf,"T1 Hit %":round(g["T1 Hit"].mean()*100,2),"Avg Hold":round(g["Holding Sessions"].mean(),1)})
    pd.DataFrame(rows).to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame([{"Stocks Loaded":len(frames),"Trades":len(t),"First Entry":str(t["Entry Date"].min()),"Last Entry":str(t["Entry Date"].max()),"Cost Round Trip %":COST_PCT,"Market Benchmark":"Equal-weighted available Nifty 200 constituent proxy; not official Nifty 200","Universe Bias":"Current constituent list; survivorship bias possible"}]).to_csv(OUT/"coverage.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Saved {len(t)} trades to {OUT}")


if __name__ == "__main__":
    main()
