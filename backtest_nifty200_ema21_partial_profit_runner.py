from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import numpy as np
import pandas as pd
import yfinance as yf

SRC=Path("historical_data_audit_results")
OUT=Path("ema21_nifty200_partial_profit_runner_results_v1")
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
    b["EMA20"]=b.Close.ewm(span=20,adjust=False).mean()
    b["EMA50"]=b.Close.ewm(span=50,adjust=False).mean()
    delta=b.Close.diff()
    gain=delta.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    loss=(-delta.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    rs=gain/loss.replace(0,np.nan)
    b["RSI14"]=100-(100/(1+rs))
    up=b.High.diff(); down=-b.Low.diff()
    plus_dm=up.where((up>down)&(up>0),0.0)
    minus_dm=down.where((down>up)&(down>0),0.0)
    prev_close=b.Close.shift(1)
    tr=pd.concat([(b.High-b.Low),(b.High-prev_close).abs(),(b.Low-prev_close).abs()],axis=1).max(axis=1)
    atr=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    plus_di=100*plus_dm.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/atr
    minus_di=100*minus_dm.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/atr
    dx=100*(plus_di-minus_di).abs()/(plus_di+minus_di).replace(0,np.nan)
    b["ADX14"]=dx.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    b["ATR14"]=atr
    b["ADX_Rising"]=b["ADX14"]>b["ADX14"].shift(1)
    return b.dropna(subset=["EMA21","EMA20","EMA50","RSI14","ADX14","ATR14"])

def trades_for(symbol,b,tf,setup,confirm,window,exit_n,variant="A_BASELINE"):
    out=[]; n=len(b)
    if n<84:return out
    c=b.Close.to_numpy(float); o=b.Open.to_numpy(float); h=b.High.to_numpy(float)
    lo=b.Low.to_numpy(float); e=b.EMA21.to_numpy(float); ema20=b.EMA20.to_numpy(float)
    atr=b.ATR14.to_numpy(float); dates=b.index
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
        raw_entry=o[ent]; entry=raw_entry*(1+COST)
        partial_exit_date=pd.NaT; partial_exit_adj=np.nan; partial_hit=False; runner_stop=raw_entry
        initial_stop=float(lo[i]); initial_risk=raw_entry-initial_stop
        target=raw_entry+2*initial_risk if initial_risk>0 else np.nan
        runner_exit_date=None; runner_exit_adj=np.nan; reason="OPEN_AT_END"; exit_type="CLOSE"
        if variant=="A_BASELINE":
            below=0; ex=None
            for j in range(ent,n-1):
                below=below+1 if c[j]<e[j] else 0
                if below>=exit_n: ex=j+1; reason=f"{exit_n}_CLOSES_BELOW_EMA21"; break
            if ex is None: ex=n-1; raw_exit=c[ex]; exit_type="CLOSE"
            else: raw_exit=o[ex]; exit_type="NEXT_OPEN"
            runner_exit_date=dates[ex]
            runner_exit_adj=raw_exit*(1-COST)
        else:
            if not np.isfinite(initial_risk) or initial_risk<=0:
                i=ent+1; continue
            ex=n-1
            for j in range(ent,n-1):
                if not partial_hit:
                    # Before 2R, protect the entire position below the reclaim candle low.
                    if lo[j]<=initial_stop:
                        fill=min(o[j],initial_stop) if o[j]>0 else initial_stop
                        runner_exit_date=dates[j]; runner_exit_adj=fill*(1-COST)
                        reason="INITIAL_SETUP_LOW_STOP"; exit_type="STOP"; ex=j; break
                    if h[j]>=target:
                        fill=max(o[j],target) if o[j]>target else target
                        partial_exit_date=dates[j]; partial_exit_adj=fill*(1-COST)
                        partial_hit=True
                        reason="50PCT_AT_2R"
                        continue
                else:
                    if variant=="B_PARTIAL2R_EMA20":
                        candidate=max(raw_entry,float(ema20[j-1])) if j>ent else raw_entry
                    else:
                        prior_high=float(np.max(h[ent:j])) if j>ent else raw_entry
                        prior_atr=float(atr[j-1]) if j>ent and np.isfinite(atr[j-1]) else 0.0
                        candidate=max(raw_entry,prior_high-3.0*prior_atr)
                    runner_stop=max(runner_stop,candidate)
                    trail=runner_stop
                    if lo[j]<=trail:
                        fill=min(o[j],trail) if o[j]>0 else trail
                        runner_exit_date=dates[j]; runner_exit_adj=fill*(1-COST)
                        reason=("RUNNER_EMA20_TRAIL" if variant=="B_PARTIAL2R_EMA20" else "RUNNER_3ATR_TRAIL")
                        exit_type="STOP"; ex=j; break
            if runner_exit_date is None:
                raw_exit=float(c[ex])
                runner_exit_date=dates[ex]; runner_exit_adj=raw_exit*(1-COST)
                exit_type="CLOSE"
                if partial_hit: reason += "_RUNNER_OPEN_AT_END"
                else: reason="NO_2R_TARGET_OPEN_AT_END"
        if not np.isfinite(runner_exit_adj) or runner_exit_adj<=0:
            i=ent+1; continue
        if partial_hit:
            net_return=((partial_exit_adj/entry-1)*0.5+(runner_exit_adj/entry-1)*0.5)*100
        else:
            net_return=(runner_exit_adj/entry-1)*100
        exit_date=runner_exit_date
        runup=float(np.max(h[ent:max(ent+1,ex+1)])/raw_entry-1)
        out.append({"Symbol":symbol,"Timeframe":tf,"Setup":setup,"Confirmation":confirm,
          "Confirm Window":window,"Exit Rule":exit_n,"Variant":variant,"Setup Date":dates[i],
          "Confirmation Date":dates[hit],"Confirmation Strength Pct":(c[hit]/level-1)*100,
          "Entry Date":dates[ent],"Entry Adjusted":entry,"Initial Stop":initial_stop,
          "Initial Risk":initial_risk,"2R Target":target,"Partial Hit":partial_hit,
          "Partial Exit Date":partial_exit_date,"Partial Exit Adjusted":partial_exit_adj,
          "Runner Exit Date":runner_exit_date,"Runner Exit Adjusted":runner_exit_adj,
          "Exit Date":exit_date,"Exit Type":exit_type,"Net Return Pct":net_return,
          "Holding Days":(exit_date-dates[ent]).days,"Max Runup Pct":runup*100,
          "Exit Reason":reason})
        i=max(ex+1,hit+1)
    return out

def portfolio(g,bars,start_date=None,end_date=None):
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
        # Realize partial exits and then final runner exits on their recorded dates.
        for s,p in list(held.items()):
            r=p["trade"]
            if not p["partial_done"] and bool(r["Partial Hit"]) and pd.Timestamp(r["Partial Exit Date"])==d:
                cash+=p["units"]*0.5*float(r["Partial Exit Adjusted"])
                p["remaining"]=0.5; p["partial_done"]=True
            if pd.Timestamp(r["Runner Exit Date"])==d:
                cash+=p["units"]*p["remaining"]*float(r["Runner Exit Adjusted"])
                del held[s]
        nav_open=cash
        for s,p in held.items():
            prior=bars[s].index[bars[s].index<d]
            if len(prior):
                nav_open+=p["units"]*p["remaining"]*float(bars[s].loc[prior[-1],"Close"])*(1-COST)
        candidates=[g.loc[ix] for ix in events.get(d,[]) if g.loc[ix,"Symbol"] not in held]
        slots=MAX_POSITIONS-len(held)
        if slots>0 and candidates:
            candidates=sorted(candidates,key=lambda r:(-float(r["Confirmation Strength Pct"]),r["Symbol"]))[:slots]
            slot_value=nav_open/MAX_POSITIONS
            allocation=min(slot_value,cash/len(candidates))
            for r in candidates:
                if allocation<=0: break
                units=allocation/float(r["Entry Adjusted"])
                cash-=allocation
                held[r["Symbol"]]={"units":units,"remaining":1.0,"partial_done":False,"trade":r}
                ntr+=1
        equity=cash
        for s,p in held.items():
            prior_or_today=bars[s].index[bars[s].index<=d]
            if len(prior_or_today):
                equity+=p["units"]*p["remaining"]*float(bars[s].loc[prior_or_today[-1],"Close"])*(1-COST)
        curve.append((d,equity,len(held))); exposure+=len(held)
    q=pd.DataFrame(curve,columns=["Date","Equity","Positions"]).set_index("Date")
    years=max((q.index[-1]-q.index[0]).days/365.25,1/365.25)
    cagr=((q.Equity.iloc[-1]**(1/years))-1)*100 if q.Equity.iloc[-1]>0 else -100
    dd=(q.Equity/q.Equity.cummax()-1).min()*100
    return {"Portfolio CAGR Pct":round(float(cagr),2),"Portfolio Max DD Pct":round(float(dd),2),
            "Portfolio Trades":ntr,"Exposure Pct":round(100*exposure/max(len(q)*MAX_POSITIONS,1),2),
            "Ending Equity":round(float(q.Equity.iloc[-1]),4)}

def load_benchmark():
    raw=yf.download("^CNX200",period="10y",interval="1d",auto_adjust=True,
                    actions=False,progress=False,threads=False)
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned no data for Nifty 200 benchmark (^CNX200).")
    close=raw["Close"]
    if isinstance(close,pd.DataFrame): close=close.iloc[:,0]
    close=pd.to_numeric(close,errors="coerce").dropna()
    ix=pd.to_datetime(close.index)
    if ix.tz is not None: ix=ix.tz_localize(None)
    close.index=ix.normalize()
    close=close[~close.index.duplicated(keep="last")].sort_index()
    if len(close)<1000:
        raise RuntimeError(f"Nifty 200 benchmark history too short: {len(close)} daily closes.")
    return close

def benchmark_metrics(series,start_date,end_date):
    x=series[(series.index>=pd.Timestamp(start_date))&(series.index<=pd.Timestamp(end_date))]
    if len(x)<2:return {"Nifty 200 CAGR Pct":np.nan,"Nifty 200 Return Pct":np.nan}
    years=max((x.index[-1]-x.index[0]).days/365.25,1/365.25)
    ret=(float(x.iloc[-1])/float(x.iloc[0])-1)*100
    cagr=((float(x.iloc[-1])/float(x.iloc[0]))**(1/years)-1)*100
    return {"Nifty 200 CAGR Pct":round(cagr,2),"Nifty 200 Return Pct":round(ret,2)}

def main():
    OUT.mkdir(exist_ok=True)
    daily=load_data()
    benchmark=load_benchmark()
    pd.DataFrame([{"Symbol":s,"Daily Bars":len(d),"First Date":d.index.min(),"Last Date":d.index.max()} for s,d in daily.items()]).to_csv(OUT/"data_quality.csv",index=False)
    bars={s:make_bars(d,"WEEKLY") for s,d in daily.items()}
    alltr=[]; summaries=[]; portfolios=[]; periods=[]
    period_defs=[("2017-2021","2017-01-01","2021-12-31"),("2022-2026","2022-01-01","2026-12-31")]
    variants=[("A_BASELINE","Control: exit after two consecutive weekly closes below EMA21"),
              ("B_PARTIAL2R_EMA20","Sell 50% at 2R; remaining 50% protected at breakeven and trailed by prior-week EMA20"),
              ("C_PARTIAL2R_ATR3","Sell 50% at 2R; remaining 50% protected at breakeven and trailed by 3x weekly ATR14")]
    for variant,description in variants:
        rows=[]
        for s,b in bars.items(): rows+=trades_for(s,b,"WEEKLY","ONE_BELOW","SETUP_CLOSE",1,2,variant=variant)
        if not rows:
            print("NO TRADES",variant,flush=True)
            continue
        g=pd.DataFrame(rows); alltr+=g.to_dict("records")
        r=g["Net Return Pct"]; losses=abs(r[r<0].sum())
        summaries.append({"Variant":variant,"Description":description,"Trades":len(g),"Stocks":g.Symbol.nunique(),"Win Rate Pct":round((r>0).mean()*100,2),"Median Return Pct":round(r.median(),2),"Mean Return Pct":round(r.mean(),2),"Profit Factor":round(r[r>0].sum()/losses,3) if losses else None,"Median Holding Days":round(g["Holding Days"].median(),1),"2R Partial Hit Rate Pct":round(g["Partial Hit"].mean()*100,2)})
        p=portfolio(g,bars); top=g.groupby("Symbol")["Net Return Pct"].sum().nlargest(5).index; p5=portfolio(g[~g.Symbol.isin(top)],bars)
        portfolios.append({"Variant":variant,"Description":description,**p,"CAGR Ex Top 5 Symbols Pct":p5["Portfolio CAGR Pct"],"Top 5 Removed":";".join(top)})
        for pname,pstart,pend in period_defs:
            pg=g[(pd.to_datetime(g["Entry Date"])>=pd.Timestamp(pstart))&(pd.to_datetime(g["Entry Date"])<=pd.Timestamp(pend))]
            pp=portfolio(pg,bars,pstart,pend); pp5=portfolio(pg[~pg.Symbol.isin(top)],bars,pstart,pend); bm=benchmark_metrics(benchmark,pstart,pend)
            periods.append({"Variant":variant,"Period":pname,**pp,**bm,"Excess CAGR Pct":round(pp["Portfolio CAGR Pct"]-bm["Nifty 200 CAGR Pct"],2) if pd.notna(pp["Portfolio CAGR Pct"]) and pd.notna(bm["Nifty 200 CAGR Pct"]) else np.nan,"CAGR Ex Top 5 Symbols Pct":pp5["Portfolio CAGR Pct"],"Top 5 Removed":";".join(top)})
        print("COMPLETED",variant,"trades",len(g),"stocks",g.Symbol.nunique(),p,flush=True)
    t=pd.DataFrame(alltr); t.to_csv(OUT/"trades.csv",index=False)
    pd.DataFrame(summaries).to_csv(OUT/"trade_summary.csv",index=False)
    pd.DataFrame(portfolios).to_csv(OUT/"portfolio_summary.csv",index=False)
    pd.DataFrame(periods).to_csv(OUT/"period_summary.csv",index=False)
    benchmark.rename("Nifty200_Close").to_csv(OUT/"nifty200_benchmark_daily.csv",header=True)
    if not t.empty:
        t.groupby(["Variant","Symbol"]).agg(Trades=("Net Return Pct","count"),Mean_Return_Pct=("Net Return Pct","mean"),Best_Runup_Pct=("Max Runup Pct","max"),Partial_2R_Hits=("Partial Hit","sum")).reset_index().to_csv(OUT/"symbol_breakdown.csv",index=False)
    manifest={"version":"NIFTY200_EMA21_PARTIAL_PROFIT_RUNNER_V1","universe":"Same 200-symbol historical audit universe used by V3; latest constituents imply survivorship bias.","baseline":"Weekly EMA21 reclaim; ONE_BELOW; confirmation above setup close within one completed weekly candle; entry next weekly open; exit after two consecutive completed weekly closes below EMA21.",
      "partial_profit_rules":{"initial_stop":"Low of the EMA21 reclaim/setup candle; trades with entry at or below that low are excluded from partial variants.","initial_risk":"Entry open minus setup candle low.","partial_target":"Sell 50% when weekly high reaches entry plus 2 times initial risk; if weekly open gaps above target, fill at weekly open.","after_partial":"Remaining 50% stop is never below breakeven.","EMA20_runner":"After 2R partial, use prior completed week's EMA20 as a ratcheting stop; execute at stop or lower opening gap.","ATR_runner":"After 2R partial, use highest weekly high since entry minus 3 times prior completed week's ATR14; ratchet and never below breakeven.","same_week_order":"Stops are checked before target to avoid optimistic same-week sequencing."},"variants":{"A":"Original EMA21 exit control","B":"50% at 2R; runner uses weekly EMA20 trailing stop","C":"50% at 2R; runner uses 3x weekly ATR trailing stop."},"filter_timing":"All added filters evaluated on completed confirmation candle before next weekly open entry.","indicators":"EMA20/EMA50 standard EMAs; RSI14 and ADX14 use Wilder-style alpha=1/14 smoothing.","portfolio_sizing":"1/20 current marked NAV per position; cash-only, no leverage; maximum 20 positions.","cost_per_side_pct":COST*100,"periods":["2017-2021","2022-2026"],"limitations":["Current constituents create survivorship bias; no point-in-time membership.","No taxes, market impact, liquidity or capacity modelling; fractional shares assumed.","Yahoo Finance adjusted daily OHLCV resampled into completed weekly bars.","Subperiod portfolios restart at 1.0 and include only trades entered within the period.","No production scanner or live app changes."]}
    (OUT/"run_manifest.json").write_text(json.dumps(manifest,indent=2))
    print(f"Nifty200 partial-profit runner comparison complete: {len(daily)} stocks; {len(t)} trade rows; {len(portfolios)} variants.",flush=True)

if __name__=="__main__": main()
