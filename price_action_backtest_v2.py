"""Independent V2 price-action swing backtest. Research only; never places orders."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token

STOCKS = [
"HDFCBANK","SBIN","RELIANCE","INFY","LT","BHARTIARTL","SUNPHARMA","MARUTI","ITC","HINDALCO",
"ULTRACEMCO","POWERGRID","DLF","TITAN","ADANIPORTS","ICICIBANK","AXISBANK","KOTAKBANK","INDUSINDBK",
"BANKBARODA","CANBK","PNB","BAJFINANCE","BAJAJFINSV","TCS","HCLTECH","WIPRO","TECHM","LTIM","ONGC",
"COALINDIA","NTPC","BPCL","IOC","GAIL","TATAPOWER","M&M","EICHERMOT","BAJAJ-AUTO","TVSMOTOR",
"HINDUNILVR","ASIANPAINT","NESTLEIND","TRENT","CIPLA","DRREDDY","DIVISLAB","APOLLOHOSP","SIEMENS","BEL"
]
HISTORY_DAYS=1825
HORIZONS=(3,5,10)
COST_PCT=0.25
DELAY=0.4
OUT=Path("price_action_v2_results")
SETUPS=[
"BASELINE - EMA20 PULLBACK",
"ENGULFING + VOLUME",
"HAMMER + VOLUME",
"STRICT MARUBOZU + VOLUME",
"STRONG CLOSE + VOLUME",
"INSIDE BAR BREAKOUT + VOLUME",
]

def prepare(raw):
    d=pd.DataFrame(raw).copy()
    if d.empty: return d
    d["date"]=pd.to_datetime(d["date"],errors="coerce")
    if d["date"].dt.tz is not None:
        d["date"]=d["date"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d=d.dropna(subset=["date","open","high","low","close"]).sort_values("date")
    d=d.drop_duplicates("date",keep="last").set_index("date")
    for c in ["open","high","low","close","volume"]:
        if c not in d: d[c]=0
        d[c]=pd.to_numeric(d[c],errors="coerce").fillna(0)
    d=d[(d[["open","high","low","close"]]>0).all(axis=1)].copy()
    d["ema20"]=d.close.ewm(span=20,adjust=False).mean()
    d["ema50"]=d.close.ewm(span=50,adjust=False).mean()
    pc=d.close.shift()
    tr=pd.concat([(d.high-d.low),(d.high-pc).abs(),(d.low-pc).abs()],axis=1).max(axis=1)
    d["atr14"]=tr.ewm(alpha=1/14,adjust=False).mean()
    rng=(d.high-d.low).replace(0,np.nan)
    d["body"]=(d.close-d.open).abs()
    d["body_ratio"]=d.body/rng
    d["close_pos"]=(d.close-d.low)/rng
    d["upper_wick"]=d.high-d[["open","close"]].max(axis=1)
    d["lower_wick"]=d[["open","close"]].min(axis=1)-d.low
    d["vol_avg20"]=d.volume.rolling(20).mean().shift(1)
    d["volume_ok"]=d.volume >= 1.5*d.vol_avg20
    # Weekly regime is based only on completed W-FRI bars.
    w=d.resample("W-FRI").agg({"close":"last"}).dropna()
    w["wema20"]=w.close.ewm(span=20,adjust=False).mean()
    w["wema50"]=w.close.ewm(span=50,adjust=False).mean()
    w["weekly_bull"]=(w.close>w.wema20)&(w.wema20>w.wema50)
    wm=w[["weekly_bull"]].reset_index()
    wm.columns=["date","weekly_bull"]
    dm=pd.merge_asof(pd.DataFrame({"date":d.index}).sort_values("date"),wm.sort_values("date"),on="date",direction="backward")
    d["weekly_bull"]=dm.set_index("date").weekly_bull.reindex(d.index).fillna(False)
    d["daily_bull"]=(d.close>d.ema50)&(d.ema20>d.ema50)
    d["pullback"]=(d.low<=d.ema20*1.01)&(d.low>=d.ema20*.97)&(d.close>=d.ema20*.99)
    d["prior20high"]=d.high.rolling(20).max().shift(1)
    prev_o,prev_c=d.open.shift(),d.close.shift()
    engulf=(d.close>d.open)&(prev_c<prev_o)&(d.open<=prev_c)&(d.close>=prev_o)&(d.body>=(prev_o-prev_c).abs())
    hammer=(d.close>d.open)&(d.lower_wick>=2*d.body)&(d.upper_wick<=.75*d.body)&(d.close_pos>=.60)
    strong=(d.close>d.open)&(d.body_ratio>=.60)&(d.close_pos>=.80)
    # Strict Marubozu: body >=85% of full range; each wick <=7.5% of range.
    marubozu=(d.close>d.open)&(d.body_ratio>=.85)&(d.upper_wick<=.075*rng)&(d.lower_wick<=.075*rng)&(d.close_pos>=.90)
    inside=(d.high.shift(1)<d.high.shift(2))&(d.low.shift(1)>d.low.shift(2))&(d.close>d.high.shift(1))&(d.close>d.open)
    common=d.weekly_bull&d.daily_bull
    pull=common&d.pullback
    vol=d.volume_ok.fillna(False)
    d[SETUPS[0]]=pull
    d[SETUPS[1]]=pull&engulf&vol
    d[SETUPS[2]]=pull&hammer&vol
    d[SETUPS[3]]=pull&marubozu&vol
    d[SETUPS[4]]=pull&strong&vol
    d[SETUPS[5]]=common&inside&vol
    return d

def simulate(symbol,d,setup,horizon):
    sigs=np.flatnonzero(d[setup].fillna(False).to_numpy())
    trades=[]
    next_free=0
    for p in sigs:
        epos=p+1
        if epos>=len(d) or epos<=next_free: continue
        s=d.iloc[p]; entrybar=d.iloc[epos]
        entry=float(entrybar.open); atr=float(s.atr14)
        stop=float(s.low)-.5*atr
        if not np.isfinite(entry) or not np.isfinite(stop) or entry<=0 or stop<=0 or stop>=entry: continue
        end=min(epos+horizon-1,len(d)-1)
        xp=float(d.iloc[end].close); xdate=d.index[end]; reason="TIME EXIT"; actual=end-epos+1; stopped=False
        for j in range(epos,end+1):
            bar=d.iloc[j]
            if float(bar.low)<=stop:
                xp=min(stop,float(bar.open)); xdate=d.index[j]; reason="STOP LOSS"; actual=j-epos+1; stopped=True; break
        gross=(xp/entry-1)*100
        net=gross-COST_PCT
        trades.append({"Symbol":symbol,"Setup":setup,"Horizon":horizon,"Signal Date":d.index[p].date().isoformat(),
        "Entry Date":d.index[epos].date().isoformat(),"Exit Date":xdate.date().isoformat(),"Entry":round(entry,2),
        "Stop":round(stop,2),"Exit":round(xp,2),"Exit Reason":reason,"Actual Sessions":actual,
        "Gross Return %":round(gross,4),"Cost %":COST_PCT,"Net Return %":round(net,4),"Win":net>0})
        # Avoid overlapping same-setup positions for this symbol and horizon.
        next_free=epos+actual-1
    return trades

def summarize(t):
    cols=["Setup","Horizon","Trades","Win Rate %","Avg Net %","Median Net %","Profit Factor","Avg Win %","Avg Loss %","Max Drawdown %"]
    if t.empty: return pd.DataFrame(columns=cols)
    out=[]
    for (setup,h),g in t.groupby(["Setup","Horizon"]):
        g=g.sort_values(["Exit Date","Entry Date","Symbol"]).copy()
        r=g["Net Return %"].astype(float)
        wins=r[r>0]; losses=r[r<0]
        pf=wins.sum()/abs(losses.sum()) if len(losses) and losses.sum()!=0 else np.nan
        # Chronological trade-sequence equity drawdown, equal-weight returns.
        equity=(1+r/100).cumprod()
        dd=(equity/equity.cummax()-1)*100
        out.append({"Setup":setup,"Horizon":h,"Trades":len(g),"Win Rate %":round((r>0).mean()*100,2),
        "Avg Net %":round(r.mean(),3),"Median Net %":round(r.median(),3),
        "Profit Factor":round(pf,3) if np.isfinite(pf) else np.nan,
        "Avg Win %":round(wins.mean(),3) if len(wins) else 0,
        "Avg Loss %":round(losses.mean(),3) if len(losses) else 0,
        "Max Drawdown %":round(dd.min(),2)})
    return pd.DataFrame(out,columns=cols).sort_values(["Horizon","Setup"])

def main():
    OUT.mkdir(exist_ok=True)
    kite,profile=connect_zerodha()
    if kite is None:
        raise RuntimeError("Zerodha authentication failed. Check that ZERODHA_API_KEY and ZERODHA_ACCESS_TOKEN are current and belong to the same Kite app. No stock scan was started.")
    print("Zerodha authentication successful.", flush=True)
    trades=[]; failed=[]
    for i,symbol in enumerate(STOCKS,1):
        print(f"[{i}/{len(STOCKS)}] {symbol}",flush=True)
        try:
            token=get_instrument_token(kite,symbol)
            if not token: raise RuntimeError("Instrument token not found")
            raw=get_historical_data(kite,token,interval="day",days=HISTORY_DAYS)
            d=prepare(raw)
            now=pd.Timestamp.now(tz="Asia/Kolkata")
            if now.hour<15 or (now.hour==15 and now.minute<45): d=d[d.index.date<now.date()]
            if len(d)<100: raise RuntimeError(f"Insufficient candles: {len(d)}")
            for setup in SETUPS:
                for h in HORIZONS: trades.extend(simulate(symbol,d,setup,h))
        except Exception as e:
            failed.append({"Symbol":symbol,"Reason":str(e)[:250]})
        time.sleep(DELAY)
    td=pd.DataFrame(trades)
    if not td.empty:
        td=td.sort_values(["Exit Date","Entry Date","Symbol","Setup","Horizon"])
    td.to_csv(OUT/"price_action_v2_trades.csv",index=False)
    summarize(td).to_csv(OUT/"price_action_v2_summary.csv",index=False)
    pd.DataFrame(failed).to_csv(OUT/"failed_stocks.csv",index=False)
    print(f"Completed: {len(STOCKS)-len(failed)}/{len(STOCKS)} stocks; {len(td)} trade records")
    print(summarize(td).to_string(index=False))

if __name__=="__main__": main()
