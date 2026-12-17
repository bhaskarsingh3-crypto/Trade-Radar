from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import numpy as np
import pandas as pd
import yfinance as yf

SRC=Path("historical_data_audit_results")
OUT=Path("monthly_weekly_21ema_results_v2")
COST=0.0015
MAX_POSITIONS=20

def load_data():
    files=sorted(SRC.rglob("*_daily_history.csv"))
    symbols=[p.name.replace("_daily_history.csv","").upper() for p in files]
    if len(files)!=200 or len(set(symbols))!=200:
        raise RuntimeError(f"Expected 200 unique audit files; got {len(files)}")
    data={}
    for k in range(0,200,20):
        batch=symbols[k:k+20]; tickers=[s+".NS" for s in batch]
        raw=yf.download(tickers,period="10y",interval="1d",auto_adjust=True,actions=False,
                        group_by="ticker",threads=True,progress=False)
        for s,t in zip(batch,tickers):
            try:
                if isinstance(raw.columns,pd.MultiIndex):
                    f=raw[t] if t in raw.columns.get_level_values(0) else raw.xs(t,axis=1,level=1)
                else: f=raw if len(batch)==1 else pd.DataFrame()
                f=f.rename(columns=str.title)[["Open","High","Low","Close","Volume"]].copy()
                ix=pd.to_datetime(f.index)
                if ix.tz is not None: ix=ix.tz_localize(None)
                f.index=ix.normalize()
                f=f.apply(pd.to_numeric,errors="coerce").dropna().sort_index()
                f=f[~f.index.duplicated(keep="last")]
                f=f[(f.Open>0)&(f.High>=f[["Open","Close","Low"]].max(axis=1))&
                    (f.Low<=f[["Open","Close","High"]].min(axis=1))]
                if len(f)>=500:data[s]=f
                print(s,len(f),flush=True)
            except Exception as e: print(s,"ERROR",e,flush=True)
    if len(data)<180: raise RuntimeError(f"Only {len(data)}/200 symbols have 500+ bars")
    return data

def make_bars(d,tf):
    rule="W-FRI" if tf=="WEEKLY" else "ME"
    b=d.resample(rule).agg({"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"}).dropna()
    now=datetime.now(ZoneInfo("Asia/Kolkata")).date()
    if len(b):
        last=b.index[-1].date()
        if (tf=="WEEKLY" and last.isocalendar()[:2]==now.isocalendar()[:2]) or (tf=="MONTHLY" and (last.year,last.month)==(now.year,now.month)):
            b=b.iloc[:-1]
    b["EMA21"]=b.Close.ewm(span=21,adjust=False).mean()
    return b.dropna(subset=["EMA21"])

def trades_for(symbol,b,tf,setup,confirm,window,exit_n):
    out=[]; n=len(b)
    if n<({"WEEKLY":80,"MONTHLY":30}[tf])+4:return out
    c=b.Close.to_numpy(float); o=b.Open.to_numpy(float); h=b.High.to_numpy(float); e=b.EMA21.to_numpy(float); dates=b.index
    i=1
    while i<n-2:
        if not(c[i]>e[i] and c[i-1]<=e[i-1]): i+=1; continue
        prior=1; q=i-2
        while q>=0 and c[q]<=e[q]: prior+=1; q-=1
        if setup=="THREE_BELOW" and prior<3: i+=1; continue
        level=c[i] if confirm=="SETUP_CLOSE" else h[i]
        hit=None
        for j in range(i+1,min(i+1+window,n-1)):
            if c[j]>level: hit=j; break
        if hit is None: i+=1; continue
        ent=hit+1
        if ent>=n or not np.isfinite(o[ent]) or o[ent]<=0: i=ent+1; continue
        below=0; ex=None; reason="OPEN_AT_END"
        for j in range(ent,n-1):
            below=below+1 if c[j]<e[j] else 0
            if below>=exit_n: ex=j+1; reason=f"{exit_n}_CLOSES_BELOW"; break
        if ex is None: ex=n-1; raw_exit=c[ex]; exit_type="CLOSE"
        else: raw_exit=o[ex]; exit_type="NEXT_OPEN"
        if not np.isfinite(raw_exit) or raw_exit<=0: i=ent+1; continue
        raw_entry=o[ent]; entry=raw_entry*(1+COST); exitp=raw_exit*(1-COST)
        hi_end=ex+1 if exit_type=="CLOSE" else ex
        runup=float(h[ent:max(ent+1,hi_end)].max()/raw_entry-1)
        out.append({"Symbol":symbol,"Timeframe":tf,"Setup":setup,"Confirmation":confirm,
          "Confirm Window":window,"Exit Rule":exit_n,"Setup Date":dates[i],"Confirmation Date":dates[hit],
          "Confirmation Strength Pct":(c[hit]/level-1)*100,"Entry Date":dates[ent],"Exit Date":dates[ex],
          "Entry Adjusted":entry,"Exit Adjusted":exitp,"Exit Type":exit_type,
          "Net Return Pct":(exitp/entry-1)*100,"Holding Days":(dates[ex]-dates[ent]).days,
          "Max Runup Pct":runup*100,"Hit 2x":runup>=1,"Hit 3x":runup>=2,"Hit 5x":runup>=4,
          "Exit Reason":reason})
        i=max(ex+1,hit+1)
    return out

def portfolio(g,bars):
    if g.empty:return {"Portfolio CAGR Pct":np.nan,"Portfolio Max DD Pct":np.nan,"Portfolio Trades":0,"Exposure Pct":0.0}
    events={}
    for ix,r in g.iterrows(): events.setdefault(pd.Timestamp(r["Entry Date"]),[]).append(ix)
    dates=sorted(set(d for b in bars.values() for d in b.index))
    cash=1.0; held={}; curve=[]; ntr=0; exposure=0
    for d in dates:
        for s,p in list(held.items()):
            r=p["trade"]
            if pd.Timestamp(r["Exit Date"])==d and r["Exit Type"]=="NEXT_OPEN":
                cash+=p["units"]*float(r["Exit Adjusted"]); del held[s]
        candidates=[g.loc[ix] for ix in events.get(d,[]) if g.loc[ix,"Symbol"] not in held]
        slots=MAX_POSITIONS-len(held)
        if slots>0 and candidates:
            candidates=sorted(candidates,key=lambda r:(-float(r["Confirmation Strength Pct"]),r["Symbol"]))[:slots]
            allocation=min(cash/len(candidates),1/MAX_POSITIONS)
            for r in candidates:
                if allocation<=0: break
                units=allocation/float(r["Entry Adjusted"]); cash-=allocation
                held[r["Symbol"]]={"units":units,"trade":r}; ntr+=1
        for s,p in list(held.items()):
            r=p["trade"]
            if pd.Timestamp(r["Exit Date"])==d and r["Exit Type"]=="CLOSE":
                cash+=p["units"]*float(r["Exit Adjusted"]); del held[s]
        equity=cash
        for s,p in held.items():
            ix=bars[s].index[bars[s].index<=d]
            if len(ix): equity+=p["units"]*float(bars[s].loc[ix[-1],"Close"])*(1-COST)
        curve.append((d,equity,len(held))); exposure+=len(held)
    q=pd.DataFrame(curve,columns=["Date","Equity","Positions"]).set_index("Date")
    years=max((q.index[-1]-q.index[0]).days/365.25,1/365.25)
    cagr=((q.Equity.iloc[-1]**(1/years))-1)*100 if q.Equity.iloc[-1]>0 else -100
    dd=(q.Equity/q.Equity.cummax()-1).min()*100
    return {"Portfolio CAGR Pct":round(float(cagr),2),"Portfolio Max DD Pct":round(float(dd),2),
            "Portfolio Trades":ntr,"Exposure Pct":round(100*exposure/max(len(q)*MAX_POSITIONS,1),2)}

def main():
    OUT.mkdir(exist_ok=True); daily=load_data()
    pd.DataFrame([{"Symbol":s,"Daily Bars":len(d),"First Date":d.index.min(),"Last Date":d.index.max()} for s,d in daily.items()]).to_csv(OUT/"data_quality.csv",index=False)
    alltr=[]; sums=[]; ports=[]
    for tf in ("MONTHLY","WEEKLY"):
        bars={s:make_bars(d,tf) for s,d in daily.items()}
        for setup in ("ONE_BELOW","THREE_BELOW"):
          for confirm in ("SETUP_CLOSE","SETUP_HIGH"):
           for window in (1,3):
            for exit_n in (1,2):
             rows=[]
             for s,b in bars.items(): rows+=trades_for(s,b,tf,setup,confirm,window,exit_n)
             if not rows: continue
             g=pd.DataFrame(rows); alltr+=rows; r=g["Net Return Pct"]
             wins=r[r>0].sum(); losses=abs(r[r<0].sum())
             sums.append({"Timeframe":tf,"Setup":setup,"Confirmation":confirm,"Confirm Window":window,"Exit Rule":exit_n,
               "Trades":len(g),"Stocks":g.Symbol.nunique(),"Win Rate Pct":round((r>0).mean()*100,2),
               "Median Return Pct":round(r.median(),2),"Mean Return Pct":round(r.mean(),2),
               "Profit Factor":round(wins/losses,3) if losses else None,"Median Holding Days":round(g["Holding Days"].median(),1),
               "2x Opportunities":int(g["Hit 2x"].sum()),"3x Opportunities":int(g["Hit 3x"].sum()),"5x Opportunities":int(g["Hit 5x"].sum())})
             p=portfolio(g,bars); top=g.groupby("Symbol")["Net Return Pct"].sum().nlargest(5).index
             p5=portfolio(g[~g.Symbol.isin(top)],bars)
             ports.append({"Timeframe":tf,"Setup":setup,"Confirmation":confirm,"Confirm Window":window,"Exit Rule":exit_n,
               **p,"CAGR Ex Top 5 Symbols Pct":p5["Portfolio CAGR Pct"],"Top 5 Removed":";".join(top)})
    t=pd.DataFrame(alltr); t.to_csv(OUT/"trades.csv",index=False)
    pd.DataFrame(sums).to_csv(OUT/"trade_summary.csv",index=False)
    pd.DataFrame(ports).to_csv(OUT/"portfolio_summary.csv",index=False)
    t.groupby(["Timeframe","Setup","Confirmation","Confirm Window","Exit Rule","Symbol"]).agg(
      Trades=("Net Return Pct","count"),Mean_Return_Pct=("Net Return Pct","mean"),
      Best_Runup_Pct=("Max Runup Pct","max"),Hit_2x=("Hit 2x","sum"),Hit_3x=("Hit 3x","sum"),Hit_5x=("Hit 5x","sum")
    ).reset_index().to_csv(OUT/"symbol_breakdown.csv",index=False)
    manifest={"version":"V2","setup":"EMA21 reclaim after one or at least three completed closes below EMA21",
      "confirmation":"Next completed candle only or within three completed candles; above setup close/high",
      "entry":"Following timeframe candle open","exit":"One or two consecutive completed closes below EMA21; next candle open",
      "portfolio":"20 equal-weight slots, no leverage, maximum one open position per symbol; simultaneous signals ranked by confirmation strength",
      "cost_per_side_pct":COST*100,"runup":"Entry bar through bar before exit-open; final close included for open-at-end trades",
      "universe":"Latest Nifty 200 list; survivorship bias remains","price_source":"Yahoo Finance auto_adjust=True",
      "limitations":["Portfolio model assumes fractional shares","No tax, market impact, liquidity or capacity modelling","Yahoo history quality varies","No production scanner changes"]}
    (OUT/"run_manifest.json").write_text(json.dumps(manifest,indent=2))
    print(f"V2 complete: {len(daily)} stocks; {len(t)} trade rows; {len(ports)} portfolio configurations",flush=True)

if __name__=="__main__": main()
