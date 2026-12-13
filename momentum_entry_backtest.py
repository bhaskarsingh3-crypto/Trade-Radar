"""Research-only comparison of momentum entry methods."""
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks

OUT = Path("momentum_entry_results")
DAYS, DELAY, TOP_N = 1900, 0.40, 30
COST_PCT, ATR_MULT, TARGET_R, MAX_HOLD = 0.25, 2.0, 2.0, 252
METHODS = ("BREAKOUT_20D", "PULLBACK_20DMA", "PULLBACK_RSI60", "PULLBACK_RSI60_RISING", "CONTINUATION_10D")


def prepare(candles):
    d = pd.DataFrame(candles)
    if d.empty or "date" not in d:
        return pd.DataFrame()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    if d["date"].dt.tz is not None:
        d["date"] = d["date"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d.dropna(subset=["date"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    if now.strftime("%H:%M") < "15:45":
        d = d[d["date"].dt.normalize() < pd.Timestamp(now.date())].reset_index(drop=True)
    for c in ("open", "high", "low", "close", "volume"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["open", "high", "low", "close", "volume"])
    d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)].reset_index(drop=True)
    if len(d) < 500:
        return pd.DataFrame()
    c, p = d.close, d.close.shift(1)
    tr = pd.concat([d.high-d.low, (d.high-p).abs(), (d.low-p).abs()], axis=1).max(axis=1)
    d["ema20"] = c.ewm(span=20, adjust=False).mean()
    d["ma20"], d["ma50"], d["ma200"] = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    d["atr"] = tr.rolling(14).mean()
    # Sequential daily Supertrend(10, 2).
    atr10 = tr.rolling(10).mean().to_numpy(dtype=float)
    mid = ((d.high + d.low) / 2).to_numpy(dtype=float)
    close_values = c.to_numpy(dtype=float)
    upper, lower = mid + 2 * atr10, mid - 2 * atr10
    fu, fl = np.full(len(d), np.nan), np.full(len(d), np.nan)
    st = np.full(len(d), np.nan)
    for k in range(len(d)):
        if not np.isfinite(atr10[k]): continue
        if k == 0 or not np.isfinite(fu[k-1]):
            fu[k], fl[k], st[k] = upper[k], lower[k], lower[k]
            continue
        fu[k] = upper[k] if upper[k] < fu[k-1] or close_values[k-1] > fu[k-1] else fu[k-1]
        fl[k] = lower[k] if lower[k] > fl[k-1] or close_values[k-1] < fl[k-1] else fl[k-1]
        if st[k-1] == fu[k-1]:
            st[k] = fu[k] if close_values[k] <= fu[k] else fl[k]
        else:
            st[k] = fl[k] if close_values[k] >= fl[k] else fu[k]
    d["supertrend_10_2"] = st
    delta = c.diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["rsi14"] = 100 - (100 / (1 + rs))
    d["vol20"] = d.volume.shift(1).rolling(20).mean()
    d["high20"], d["high10"] = d.high.shift(1).rolling(20).max(), d.high.shift(1).rolling(10).max()
    d["range10"] = d.high.rolling(10).max()/d.low.rolling(10).min()-1
    d["trend"] = (c>d.ma20)&(d.ma20>d.ma50)&(d.ma50>d.ma200)&(d.ma50>d.ma50.shift(20))
    return d


def rank_snapshots(data):
    rows = []
    for sym, d in data.items():
        x=d.copy(); x["period"]=x.date.dt.to_period("M")
        monthly=x.groupby("period").close.last()
        for p in monthly.index:
            if p-6 not in monthly.index or p-12 not in monthly.index: continue
            end=x[x.period==p]
            if end.empty: continue
            date=end.date.iloc[-1]; px=float(end.close.iloc[-1])
            p6,p12=float(monthly.loc[p-6]),float(monthly.loc[p-12])
            hist=x[x.date<=date].close.astype(float)
            lr=np.log(hist/hist.shift()).dropna().tail(252)
            if len(lr)<252 or min(px,p6,p12)<=0: continue
            vol=float(lr.std(ddof=1)*np.sqrt(252))
            if not np.isfinite(vol) or vol<=0: continue
            r6,r12=px/p6-1,px/p12-1
            rows.append({"symbol":sym,"period":p,"r6":r6,"r12":r12,"a6":r6/vol,"a12":r12/vol})
    m=pd.DataFrame(rows); result={}
    if m.empty: return result
    for p,g in m.groupby("period"):
        g=g.copy()
        for col in ("a6","a12"):
            sd=g[col].std(ddof=0); g["z"+col]=0 if not np.isfinite(sd) or sd==0 else (g[col]-g[col].mean())/sd
        z=.5*g.za6+.5*g.za12
        g["score"]=np.where(z>=0,1+z,1/(1-z))
        g=g.sort_values(["score","r12"],ascending=False).head(TOP_N)
        result[p]={r.symbol:{"rank":i+1,"r6":r.r6,"r12":r.r12} for i,r in enumerate(g.itertuples())}
    return result


def trigger(method,r,previous_rsi=None):
    if not bool(r.trend): return False
    if method=="BREAKOUT_20D":
        return r.close>r.high20 and r.vol20>0 and r.volume>=1.5*r.vol20
    if method in ("PULLBACK_20DMA", "PULLBACK_RSI60", "PULLBACK_RSI60_RISING"):
        base = r.close>r.ma50 and abs(r.close/r.ma20-1)<=.03 and r.close>r.open
        if method == "PULLBACK_RSI60":
            return base and r.rsi14 > 60
        if method == "PULLBACK_RSI60_RISING":
            return base and r.rsi14 > 60 and previous_rsi is not None and r.rsi14 > previous_rsi
        return base
    if method=="CONTINUATION_10D":
        return r.close>r.high10 and r.vol20>0 and r.volume>=1.2*r.vol20 and r.range10<=.12
    return False


def simulate(sym, method, exit_model, d, i, leader):
    en = i + 1
    if en >= len(d):
        return None
    entry = float(d.iloc[en].open)
    atr = float(d.iloc[i].atr)
    if not np.isfinite(atr) or atr <= 0 or entry <= 0:
        return None
    stop = entry - ATR_MULT * atr
    if stop <= 0:
        return None
    risk = entry - stop
    target = entry + TARGET_R * risk
    rem, realized, hit = 1.0, 0.0, False
    end = min(en + MAX_HOLD - 1, len(d) - 1)
    reason = "TIME_EXIT"
    exitpx = float(d.iloc[end].close)
    for j in range(en, end + 1):
        b = d.iloc[j]
        # The prior two completed closes are known before today's open.
        # Execute the runner exit at today's open, not tomorrow's open.
        if hit and exit_model != "SUPERTREND_10_2" and j >= en + 2:
            window = d.iloc[j-2:j]
            below_ema = bool((window.close < window.ema20).all())
            below_sma50 = bool((window.close < window.ma50).all())
            below_rsi = bool((window.rsi14 < 50).all())
            should_exit = {
                "EMA20_2CLOSE": below_ema,
                "SMA50_2CLOSE": below_sma50,
                "RSI14_BELOW_50_2CLOSE": below_rsi,
                "EMA20_OR_RSI50": below_ema or below_rsi,
            }[exit_model]
            if should_exit:
                exitpx = float(b.open)
                realized += rem * (exitpx - entry)
                rem = 0.0
                reason = exit_model
                end = j
                break
        op, lo, hi = float(b.open), float(b.low), float(b.high)
        active = entry if hit else stop
        if hit and exit_model == "SUPERTREND_10_2" and j > en:
            prior_st = float(d.iloc[j-1].supertrend_10_2)
            if np.isfinite(prior_st):
                active = max(active, prior_st)
        if op <= active or lo <= active:
            exitpx = op if op <= active else active
            realized += rem * (exitpx - entry)
            rem = 0.0
            reason = ("BREAKEVEN" if hit else "STOP") + ("_GAP" if op <= active else "")
            end = j
            break
        if not hit and hi >= target:
            realized += 0.5 * (target - entry)
            rem = 0.5
            hit = True
    if rem > 0:
        exitpx = float(d.iloc[end].close)
        realized += rem * (exitpx - entry)
    net = realized / entry * 100 - COST_PCT
    return {
        "Symbol": sym, "Method": method, "Exit Model": exit_model,
        "Signal Date": d.iloc[i].date, "Entry Date": d.iloc[en].date,
        "Exit Date": d.iloc[end].date, "Entry": entry, "Initial Stop": stop,
        "T1 2R": target, "Exit Price": exitpx, "Exit Reason": reason,
        "T1 Hit": hit, "Momentum Rank": leader["rank"],
        "6M Return at Signal %": leader["r6"] * 100,
        "12M Return at Signal %": leader["r12"] * 100,
        "Net Return %": net, "Net R": (net / 100) / (risk / entry),
        "Holding Days": end - en + 1,
    }

def summary(trades, group_cols):
    out = []
    if trades.empty:
        return pd.DataFrame()
    for keys, g in trades.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        r = g["Net Return %"]
        win, loss = r[r > 0], r[r < 0]
        row = dict(zip(group_cols, keys))
        row.update({
            "Trades": len(g),
            "Win Rate %": round((r > 0).mean() * 100, 2),
            "Avg Net Return %": round(r.mean(), 3),
            "Median Net Return %": round(r.median(), 3),
            "Profit Factor": round(win.sum() / abs(loss.sum()), 3) if len(loss) else float("inf"),
            "Avg Net R": round(g["Net R"].mean(), 3),
            "T1 Hit Rate %": round(g["T1 Hit"].mean() * 100, 2),
            "Avg Holding Days": round(g["Holding Days"].mean(), 1),
        })
        out.append(row)
    return pd.DataFrame(out)

def main():
    OUT.mkdir(exist_ok=True)
    kite,_=connect_zerodha()
    if kite is None: raise RuntimeError("Zerodha connection failed; verify Actions secrets.")
    universe=get_nifty200_stocks()
    nfo=pd.DataFrame(kite.instruments("NFO"))
    eligible=set(nfo.loc[nfo.instrument_type.astype(str).str.upper().eq("FUT"),"name"].astype(str).str.upper())
    # Download the full Nifty 200 for market breadth; only current F&O-eligible names are traded in the simulated portfolio.
    symbols=list(universe)
    trade_symbols={s for s in symbols if s.upper() in eligible}
    data,errors={},[]
    for i,sym in enumerate(symbols,1):
        try:
            token=get_instrument_token(kite,sym)
            raw=get_historical_data(kite,token,interval="day",days=DAYS,symbol=sym) if token else []
            d=prepare(raw)
            if d.empty: errors.append({"Symbol":sym,"Error":"Missing token or insufficient history"})
            else: data[sym]=d
        except Exception as e: errors.append({"Symbol":sym,"Error":str(e)})
        print(f"Downloaded {i}/{len(symbols)}: {sym}")
        if i<len(symbols): time.sleep(DELAY)
    snaps=rank_snapshots(data); trades=[]; horizon_rows=[]
    exit_models = ("EMA20_2CLOSE", "SMA50_2CLOSE", "RSI14_BELOW_50_2CLOSE", "EMA20_OR_RSI50", "SUPERTREND_10_2")
    breadth_filters=(None,40,50,60)
    # Equal-weight breadth: share of available Nifty 200 stocks above 50DMA with a rising 50DMA.
    breadth_parts=[]
    for bsym,bd in data.items():
        healthy=(bd.close>bd.ma50)&(bd.ma50>bd.ma50.shift(20))
        breadth_parts.append(pd.Series(healthy.to_numpy(dtype=float),index=pd.to_datetime(bd.date),name=bsym))
    breadth_frame=pd.concat(breadth_parts,axis=1) if breadth_parts else pd.DataFrame()
    breadth_count=breadth_frame.notna().sum(axis=1) if not breadth_frame.empty else pd.Series(dtype=float)
    breadth_pct=(breadth_frame.sum(axis=1,min_count=1)/breadth_count.replace(0,np.nan)*100) if not breadth_frame.empty else pd.Series(dtype=float)
    breadth_pct=breadth_pct[breadth_count>=100]
    for sym,d in data.items():
        if sym not in trade_symbols: continue
        last_exit={(m,e,bf):-1 for m in METHODS for e in exit_models for bf in breadth_filters}
        for i in range(250,len(d)-1):
            p=d.iloc[i].date.to_period("M")-1; leader=snaps.get(p,{}).get(sym)
            if not leader or leader["r6"]<=0 or leader["r12"]<=0: continue
            breadth_value=breadth_pct.get(pd.Timestamp(d.iloc[i].date),np.nan)
            for method in METHODS:
                if not trigger(method,d.iloc[i],d.iloc[i-1].rsi14): continue
                # Fixed forward horizons measure whether selected leaders sustain momentum. Signals are overlapping observations, not independent portfolio trades.
                horizon_entry = i + 1
                if horizon_entry < len(d):
                    entry_px = float(d.iloc[horizon_entry].open)
                    if np.isfinite(entry_px) and entry_px > 0:
                        for horizon, label in ((63, "3M"), (126, "6M"), (252, "12M")):
                            h_end = horizon_entry + horizon - 1
                            if h_end < len(d):
                                future = d.iloc[horizon_entry:h_end+1]
                                horizon_rows.append({
                                    "Symbol": sym, "Method": method,
                                    "Signal Date": d.iloc[i].date, "Horizon": label,
                                    "Return %": (float(d.iloc[h_end].close)/entry_px-1)*100,
                                    "Max Upside %": (float(future.high.max())/entry_px-1)*100,
                                    "Max Drawdown %": (float(future.low.min())/entry_px-1)*100,
                                    "Market Breadth %": round(float(breadth_value), 2) if np.isfinite(breadth_value) else np.nan
                                })
                for breadth_filter in breadth_filters:
                    if breadth_filter is not None and (not np.isfinite(breadth_value) or breadth_value < breadth_filter): continue
                    for exit_model in exit_models:
                        key=(method,exit_model,breadth_filter)
                        if i<=last_exit[key]: continue
                        t=simulate(sym,method,exit_model,d,i,leader)
                        if t:
                            t["Breadth Filter %"]="NONE" if breadth_filter is None else breadth_filter
                            t["Market Breadth %"]=round(float(breadth_value),2) if np.isfinite(breadth_value) else np.nan
                            trades.append(t)
                            last_exit[key]=int(d.index[d.date==t["Exit Date"]][0])
    td=pd.DataFrame(trades)
    sm=summary(td,["Method","Breadth Filter %","Exit Model"])
    hd=pd.DataFrame(horizon_rows)
    if not hd.empty:
        # Expand the same forward outcomes across the four breadth policies so we can measure
        # not only trade expectancy but also how many future leaders each filter excludes.
        horizon_variants = []
        for breadth_filter in breadth_filters:
            if breadth_filter is None:
                part = hd.copy()
                part["Breadth Filter %"] = "NONE"
            else:
                part = hd[hd["Market Breadth %"] >= breadth_filter].copy()
                part["Breadth Filter %"] = breadth_filter
            if not part.empty:
                horizon_variants.append(part)
        hdf = pd.concat(horizon_variants, ignore_index=True) if horizon_variants else pd.DataFrame()
        hs = hdf.groupby(["Method","Breadth Filter %","Horizon"]).agg(
            Signals=("Return %","size"),
            Avg_Return_Pct=("Return %","mean"),
            Median_Return_Pct=("Return %","median"),
            Positive_Return_Pct=("Return %",lambda x:(x>0).mean()*100),
            Winners_20Pct=("Return %",lambda x:(x>=20).mean()*100),
            Winners_30Pct=("Return %",lambda x:(x>=30).mean()*100),
            Winners_50Pct=("Return %",lambda x:(x>=50).mean()*100),
            Winners_100Pct=("Return %",lambda x:(x>=100).mean()*100),
            Avg_Max_Upside_Pct=("Max Upside %","mean"),
            Avg_Max_Drawdown_Pct=("Max Drawdown %","mean")
        ).round(2).reset_index()
        hd.to_csv(OUT/"signal_horizon_returns.csv",index=False)
        hdf.to_csv(OUT/"breadth_horizon_signals.csv",index=False)
        hs.to_csv(OUT/"horizon_summary.csv",index=False)
    if not td.empty:
        td["Signal Year"] = pd.to_datetime(td["Signal Date"]).dt.year
        yearly=summary(td,["Method","Breadth Filter %","Exit Model","Signal Year"])
        yearly.to_csv(OUT/"yearly_summary.csv",index=False)
    td.to_csv(OUT/"trades.csv",index=False); sm.to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(errors).to_csv(OUT/"data_errors.csv",index=False)
    (OUT/"methodology.txt").write_text(
      "Research only. Current Nifty 200 constituents and current F&O eligibility are applied to all historical dates (survivorship/constituent bias). Full current Nifty 200 history estimates breadth; simulated entries are restricted to current F&O-eligible names. "
      "Breadth variants: no filter, or require at least 40%, 50%, or 60% of available Nifty 200 names to close above 50DMA while 50DMA is above its value 20 sessions earlier. Breadth is measured after the signal-day close; entry remains next-session open. At least 100 stocks must have valid breadth data. "
      "Monthly top-30 cohort uses month-end 6M/12M returns divided by one-year annualised daily log-return volatility, then cross-sectional z-scores. "
      "Daily signals require positive 6M/12M returns and close>20DMA>50DMA>200DMA with rising 50DMA. "
      "BREAKOUT_20D: prior 20-session high plus 1.5x prior 20-session volume. "
      "PULLBACK_20DMA: bullish close within 3% of 20DMA and above 50DMA. "
      "PULLBACK_RSI60: same pullback plus RSI14>60. PULLBACK_RSI60_RISING: same pullback plus RSI14>60 and greater than prior day's RSI. "
      "CONTINUATION_10D: 10-session consolidation range <=12%, close above prior 10-session high, volume >=1.2x prior 20-session average. "
      "Entry next session open; initial stop 2 ATR(14); sell 50% at +2R; move runner stop to breakeven. Compare runner exits: two closes below EMA20, two closes below SMA50, two RSI14 closes below 50, or EMA20/RSI combined. Maximum hold 252 sessions; Supertrend(10,2) ratchets the runner stop using the prior completed day's value. "
      "Conservative stop-first OHLC handling; estimated round-trip cost 0.25%. Sequential trade drawdown is not portfolio drawdown. "
      "No concurrent portfolio, taxes, market impact, liquidity constraints, or historical constituent reconstruction. Do not treat as proof of future performance.\n",
      encoding="utf-8")
    print("\n",sm.to_string(index=False) if not sm.empty else "No trades generated")
    print("Results:",OUT.resolve())


if __name__=="__main__":
    main()
