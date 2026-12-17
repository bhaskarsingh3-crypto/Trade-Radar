from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import numpy as np
import pandas as pd
import yfinance as yf

SRC=Path("historical_data_audit_results")
OUT=Path("monthly_weekly_21ema_results_v4_nifty500")
COST=0.0015
MAX_POSITIONS=20

def load_data():
    import requests, io
    audit=sorted(SRC.rglob("*_daily_history.csv"))
    n200={p.name.replace("_daily_history.csv","").upper() for p in audit}
    if len(n200)!=200: raise RuntimeError(f"Expected 200 baseline symbols, got {len(n200)}")
    urls=["https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
          "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"]
    frame=None; errors=[]
    for url in urls:
        try:
            q=requests.get(url,headers={"User-Agent":"Mozilla/5.0","Accept":"text/csv,*/*"},timeout=45); q.raise_for_status()
            f=pd.read_csv(io.BytesIO(q.content)); f.columns=[str(c).strip().upper() for c in f.columns]
            if "SYMBOL" in f.columns: frame=f; break
        except Exception as e: errors.append(str(e))
    if frame is None: raise RuntimeError("Nifty 500 constituent CSV unavailable: "+";".join(errors))
    frame["SYMBOL"]=frame["SYMBOL"].astype(str).str.strip().str.upper()
    if "SERIES" in frame: frame=frame[frame["SERIES"].astype(str).str.upper().isin(["EQ","BE","RR"])]
    symbols=sorted(set(frame.SYMBOL)-{"","NAN","DUMMYHEG"})
    if not 480<=len(symbols)<=510: raise RuntimeError(f"Unexpected Nifty 500 count {len(symbols)}")
    universes={"NIFTY200":sorted(n200 & set(symbols)),"NIFTY201_500":sorted(set(symbols)-n200),"NIFTY500":symbols}
    if len(universes["NIFTY200"])<180 or len(universes["NIFTY201_500"])<250: raise RuntimeError(f"Bad cohort sizes: { {k:len(v) for k,v in universes.items()} }")
    data={}
    for k in range(0,len(symbols),20):
        batch=symbols[k:k+20]; tickers=[s+".NS" for s in batch]
        raw=yf.download(tickers,period="10y",interval="1d",auto_adjust=True,actions=False,group_by="ticker",threads=True,progress=False)
        for s,t in zip(batch,tickers):
            try:
                if isinstance(raw.columns,pd.MultiIndex): f=raw[t] if t in raw.columns.get_level_values(0) else raw.xs(t,axis=1,level=1)
                else: f=raw if len(batch)==1 else pd.DataFrame()
                f=f.rename(columns=str.title)[["Open","High","Low","Close","Volume"]].copy()
                ix=pd.to_datetime(f.index)
                if ix.tz is not None: ix=ix.tz_localize(None)
                f.index=ix.normalize(); f=f.apply(pd.to_numeric,errors="coerce").dropna().sort_index()
                f=f[~f.index.duplicated(keep="last")]
                f=f[(f.Open>0)&(f.High>=f[["Open","Close","Low"]].max(axis=1))&(f.Low<=f[["Open","Close","High"]].min(axis=1))]
                if len(f)>=500: data[s]=f
                print(s,len(f),flush=True)
            except Exception as e: print(s,"ERROR",e,flush=True)
    usable={u:[s for s in members if s in data] for u,members in universes.items()}
    if len(usable["NIFTY200"])<180 or len(usable["NIFTY201_500"])<220 or len(usable["NIFTY500"])<430:
        raise RuntimeError("Insufficient usable history "+str({k:len(v) for k,v in usable.items()}))
    return data,usable,universes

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

def portfolio(g,bars,start_date=None,end_date=None):
    """Compounded portfolio: each new slot is sized at 1/MAX_POSITIONS of current NAV."""
    if g.empty:
        return {"Portfolio CAGR Pct":np.nan,"Portfolio Max DD Pct":np.nan,
                "Portfolio Trades":0,"Exposure Pct":0.0,"Ending Equity":1.0}
    events={}
    for ix,r in g.iterrows():
        d=pd.Timestamp(r["Entry Date"])
        if start_date is not None and d<pd.Timestamp(start_date): continue
        if end_date is not None and d>pd.Timestamp(end_date): continue
        events.setdefault(d,[]).append(ix)
    dates=sorted(set(d for b in bars.values() for d in b.index
                     if (start_date is None or d>=pd.Timestamp(start_date))
                     and (end_date is None or d<=pd.Timestamp(end_date))))
    if len(dates)<2:
        return {"Portfolio CAGR Pct":np.nan,"Portfolio Max DD Pct":np.nan,
                "Portfolio Trades":0,"Exposure Pct":0.0,"Ending Equity":1.0}
    cash=1.0; held={}; curve=[]; ntr=0; exposure=0
    for d in dates:
        # Realize exits at the next bar open before allocating fresh capital.
        for s,p in list(held.items()):
            r=p["trade"]
            if pd.Timestamp(r["Exit Date"])==d and r["Exit Type"]=="NEXT_OPEN":
                cash+=p["units"]*float(r["Exit Adjusted"]); del held[s]
        # Mark existing positions using the most recent completed bar BEFORE today's open.
        nav_open=cash
        for s,p in held.items():
            prior=bars[s].index[bars[s].index<d]
            if len(prior):
                nav_open+=p["units"]*float(bars[s].loc[prior[-1],"Close"])*(1-COST)
        candidates=[g.loc[ix] for ix in events.get(d,[]) if g.loc[ix,"Symbol"] not in held]
        slots=MAX_POSITIONS-len(held)
        if slots>0 and candidates:
            candidates=sorted(candidates,key=lambda r:(-float(r["Confirmation Strength Pct"]),r["Symbol"]))[:slots]
            # One slot is 1/20th of CURRENT marked NAV; never borrow or exceed cash.
            slot_value=nav_open/MAX_POSITIONS
            allocation=min(slot_value,cash/len(candidates))
            for r in candidates:
                if allocation<=0: break
                units=allocation/float(r["Entry Adjusted"])
                cash-=allocation
                held[r["Symbol"]]={"units":units,"trade":r}
                ntr+=1
        # Close-based exits are booked at the adjusted close on their signal exit date.
        for s,p in list(held.items()):
            r=p["trade"]
            if pd.Timestamp(r["Exit Date"])==d and r["Exit Type"]=="CLOSE":
                cash+=p["units"]*float(r["Exit Adjusted"]); del held[s]
        equity=cash
        for s,p in held.items():
            prior_or_today=bars[s].index[bars[s].index<=d]
            if len(prior_or_today):
                equity+=p["units"]*float(bars[s].loc[prior_or_today[-1],"Close"])*(1-COST)
        curve.append((d,equity,len(held))); exposure+=len(held)
    q=pd.DataFrame(curve,columns=["Date","Equity","Positions"]).set_index("Date")
    years=max((q.index[-1]-q.index[0]).days/365.25,1/365.25)
    cagr=((q.Equity.iloc[-1]**(1/years))-1)*100 if q.Equity.iloc[-1]>0 else -100
    dd=(q.Equity/q.Equity.cummax()-1).min()*100
    return {"Portfolio CAGR Pct":round(float(cagr),2),"Portfolio Max DD Pct":round(float(dd),2),
            "Portfolio Trades":ntr,"Exposure Pct":round(100*exposure/max(len(q)*MAX_POSITIONS,1),2),
            "Ending Equity":round(float(q.Equity.iloc[-1]),4)}

def load_benchmarks():
    out={}
    for label,ticker in (("NIFTY200","^CNX200"),("NIFTY500","^CRSLDX")):
        raw=yf.download(ticker,period="10y",interval="1d",auto_adjust=True,actions=False,progress=False,threads=False)
        if raw.empty: raise RuntimeError(f"No benchmark data for {label} {ticker}")
        close=raw["Close"]
        if isinstance(close,pd.DataFrame): close=close.iloc[:,0]
        close=pd.to_numeric(close,errors="coerce").dropna(); ix=pd.to_datetime(close.index)
        if ix.tz is not None: ix=ix.tz_localize(None)
        close.index=ix.normalize(); close=close[~close.index.duplicated(keep="last")].sort_index()
        if len(close)<1000: raise RuntimeError(f"Benchmark {label} history too short: {len(close)}")
        out[label]=close
    return out

def benchmark_metrics(series,start_date,end_date,label):
    x=series[(series.index>=pd.Timestamp(start_date))&(series.index<=pd.Timestamp(end_date))]
    if len(x)<2: return {f"{label} CAGR Pct":np.nan,f"{label} Return Pct":np.nan}
    years=max((x.index[-1]-x.index[0]).days/365.25,1/365.25)
    ret=(float(x.iloc[-1])/float(x.iloc[0])-1)*100
    cagr=((float(x.iloc[-1])/float(x.iloc[0]))**(1/years)-1)*100
    return {f"{label} CAGR Pct":round(cagr,2),f"{label} Return Pct":round(ret,2)}

def benchmark_metrics(series,start_date,end_date):
    x=series[(series.index>=pd.Timestamp(start_date))&(series.index<=pd.Timestamp(end_date))]
    if len(x)<2:return {"Nifty 200 CAGR Pct":np.nan,"Nifty 200 Return Pct":np.nan}
    years=max((x.index[-1]-x.index[0]).days/365.25,1/365.25)
    ret=(float(x.iloc[-1])/float(x.iloc[0])-1)*100
    cagr=((float(x.iloc[-1])/float(x.iloc[0]))**(1/years)-1)*100
    return {"Nifty 200 CAGR Pct":round(cagr,2),"Nifty 200 Return Pct":round(ret,2)}

def main():
    OUT.mkdir(exist_ok=True)
    daily,usable,members=load_data()
    benchmarks=load_benchmarks()
    pd.DataFrame([{"Symbol":s,"Daily Bars":len(d),"First Date":d.index.min(),"Last Date":d.index.max()} for s,d in daily.items()]).to_csv(OUT/"data_quality.csv",index=False)
    pd.DataFrame([{"Universe":u,"Constituents":len(m),"Usable":len(usable[u]),"Symbols":";".join(m)} for u,m in members.items()]).to_csv(OUT/"universe_membership.csv",index=False)
    alltr=[]; sums=[]; ports=[]; periods=[]
    period_defs=[("2017-2021","2017-01-01","2021-12-31"),("2022-2026","2022-01-01","2026-12-31")]
    bars_tf={tf:{s:make_bars(d,tf) for s,d in daily.items()} for tf in ("MONTHLY","WEEKLY")}
    for universe,syms in usable.items():
      for tf in ("MONTHLY","WEEKLY"):
       bars={s:bars_tf[tf][s] for s in syms}
       for setup in ("ONE_BELOW","THREE_BELOW"):
        for confirm in ("SETUP_CLOSE","SETUP_HIGH"):
         for window in (1,3):
          for exit_n in (1,2):
           rows=[]
           for s,bar in bars.items(): rows+=trades_for(s,bar,tf,setup,confirm,window,exit_n)
           if not rows: continue
           g=pd.DataFrame(rows); g.insert(0,"Universe",universe); alltr+=g.to_dict("records")
           r=g["Net Return Pct"]; losses=abs(r[r<0].sum())
           sums.append({"Universe":universe,"Timeframe":tf,"Setup":setup,"Confirmation":confirm,"Confirm Window":window,"Exit Rule":exit_n,
             "Trades":len(g),"Stocks":g.Symbol.nunique(),"Win Rate Pct":round((r>0).mean()*100,2),"Median Return Pct":round(r.median(),2),
             "Mean Return Pct":round(r.mean(),2),"Profit Factor":round(r[r>0].sum()/losses,3) if losses else None,
             "Median Holding Days":round(g["Holding Days"].median(),1),"2x Opportunities":int(g["Hit 2x"].sum()),
             "3x Opportunities":int(g["Hit 3x"].sum()),"5x Opportunities":int(g["Hit 5x"].sum())})
           p=portfolio(g,bars); top=g.groupby("Symbol")["Net Return Pct"].sum().nlargest(5).index
           p5=portfolio(g[~g.Symbol.isin(top)],bars)
           ports.append({"Universe":universe,"Timeframe":tf,"Setup":setup,"Confirmation":confirm,"Confirm Window":window,"Exit Rule":exit_n,
             **p,"CAGR Ex Top 5 Symbols Pct":p5["Portfolio CAGR Pct"],"Top 5 Removed":";".join(top)})
           for pname,ps,pe in period_defs:
            pg=g[(pd.to_datetime(g["Entry Date"])>=pd.Timestamp(ps))&(pd.to_datetime(g["Entry Date"])<=pd.Timestamp(pe))]
            pp=portfolio(pg,bars,ps,pe); pp5=portfolio(pg[~pg.Symbol.isin(top)],bars,ps,pe)
            bm2=benchmark_metrics(benchmarks["NIFTY200"],ps,pe,"Nifty 200")
            bm5=benchmark_metrics(benchmarks["NIFTY500"],ps,pe,"Nifty 500")
            periods.append({"Universe":universe,"Period":pname,"Timeframe":tf,"Setup":setup,"Confirmation":confirm,
              "Confirm Window":window,"Exit Rule":exit_n,**pp,**bm2,**bm5,
              "Excess vs Nifty 200 Pct":round(pp["Portfolio CAGR Pct"]-bm2["Nifty 200 CAGR Pct"],2) if pd.notna(pp["Portfolio CAGR Pct"]) and pd.notna(bm2["Nifty 200 CAGR Pct"]) else np.nan,
              "Excess vs Nifty 500 Pct":round(pp["Portfolio CAGR Pct"]-bm5["Nifty 500 CAGR Pct"],2) if pd.notna(pp["Portfolio CAGR Pct"]) and pd.notna(bm5["Nifty 500 CAGR Pct"]) else np.nan,
              "CAGR Ex Top 5 Symbols Pct":pp5["Portfolio CAGR Pct"],"Top 5 Removed":";".join(top)})
    t=pd.DataFrame(alltr); t.to_csv(OUT/"trades.csv",index=False)
    pd.DataFrame(sums).to_csv(OUT/"trade_summary.csv",index=False)
    pd.DataFrame(ports).to_csv(OUT/"portfolio_summary.csv",index=False)
    pd.DataFrame(periods).to_csv(OUT/"period_summary.csv",index=False)
    for name,series in benchmarks.items(): series.rename(name+"_Close").to_csv(OUT/(name.lower()+"_benchmark_daily.csv"),header=True)
    t.groupby(["Universe","Timeframe","Setup","Confirmation","Confirm Window","Exit Rule","Symbol"]).agg(
      Trades=("Net Return Pct","count"),Mean_Return_Pct=("Net Return Pct","mean"),Best_Runup_Pct=("Max Runup Pct","max"),
      Hit_2x=("Hit 2x","sum"),Hit_3x=("Hit 3x","sum"),Hit_5x=("Hit 5x","sum")).reset_index().to_csv(OUT/"symbol_breakdown.csv",index=False)
    manifest={"version":"V4_NIFTY500","portfolio_sizing":"V3 sizing retained: 1/20 current marked NAV per slot, cash-only, no leverage.",
      "rules":"Unchanged V3 EMA21 reclaim, confirmation, next-candle-open entry and 1/2 consecutive close-below-EMA21 exits.",
      "universes":"NIFTY200 baseline from V3 audit symbols; NIFTY201_500 current Nifty500 minus baseline; NIFTY500 full current constituents.",
      "benchmarks":{"NIFTY200":"^CNX200","NIFTY500":"^CRSLDX"},"periods":["2017-2021","2022-2026"],"cost_per_side_pct":COST*100,
      "limitations":["Current constituents cause survivorship bias; not point-in-time membership.","No tax, market impact, liquidity or capacity modelling.",
      "Fractional shares assumed; each subperiod portfolio restarts at 1.0.","20-position limit applied independently to each universe.","No live scanner changes."]}
    (OUT/"run_manifest.json").write_text(json.dumps(manifest,indent=2))
    print("V4 complete:",{u:len(v) for u,v in usable.items()},f"{len(t)} trades; {len(ports)} portfolio rows; {len(periods)} period rows",flush=True)

if __name__=="__main__": main()
