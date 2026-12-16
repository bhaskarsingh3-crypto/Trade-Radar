from pathlib import Path
from datetime import datetime, timezone
import json, math
import numpy as np
import pandas as pd
import yfinance as yf

INPUT=Path("historical_data_audit_results")
OUT=Path("multi_year_breakout_results/v4")
EXPECTED=200
LOOKBACKS={"2Y":504,"3Y":756,"4Y":1008,"5Y":1260,"6Y":1512}
BUFFER=0.01
VOL_MIN=2.0
STOP_ATR=2.0
MAX_HOLD=250
INITIAL=1_000_000.0
PORTFOLIOS=[{"max_positions":n,"risk_per_trade_pct":r} for n in (5,10) for r in (0.5,1.0)]
STRESSES=[
 {"stress":"Base","slippage_each_side_pct":0.0,"round_trip_cost_pct":0.10},
 {"stress":"Moderate","slippage_each_side_pct":0.10,"round_trip_cost_pct":0.10},
 {"stress":"Severe","slippage_each_side_pct":0.25,"round_trip_cost_pct":0.25},
]

def load_stock(path):
 d=pd.read_csv(path)
 cols=["Date","Open","High","Low","Close","Volume"]
 if any(c not in d.columns for c in cols): raise ValueError("Missing OHLCV columns")
 d=d[cols].copy()
 d["Date"]=pd.to_datetime(d.Date,errors="coerce").dt.normalize()
 for c in cols[1:]: d[c]=pd.to_numeric(d[c],errors="coerce")
 d=d.dropna().sort_values("Date").drop_duplicates("Date",keep="last").reset_index(drop=True)
 d=d[(d.Open>0)&(d.High>=d[["Open","Close","Low"]].max(axis=1))&(d.Low<=d[["Open","Close","High"]].min(axis=1))&(d.Volume>=0)].reset_index(drop=True)
 d["EMA50"]=d.Close.ewm(span=50,adjust=False).mean()
 pc=d.Close.shift(1)
 tr=pd.concat([d.High-d.Low,(d.High-pc).abs(),(d.Low-pc).abs()],axis=1).max(axis=1)
 d["ATR14"]=tr.ewm(alpha=1/14,adjust=False).mean()
 d["VolAvg20"]=d.Volume.shift(1).rolling(20).mean()
 d["VolRatio"]=d.Volume/d.VolAvg20.replace(0,np.nan)
 return d

def signals_for(symbol,d,lookback):
 if len(d)<=lookback+2: return []
 prior=d.High.shift(1).rolling(lookback,min_periods=lookback).max()
 trades=[]
 for i in range(1,len(d)-1):
  row=d.iloc[i]; prev=d.iloc[i-1]
  level=prior.iloc[i]; prev_level=prior.iloc[i-1]
  if pd.isna(level) or pd.isna(prev_level) or pd.isna(row.VolRatio) or pd.isna(row.ATR14): continue
  if not (row.Close>level*(1+BUFFER) and prev.Close<=prev_level*(1+BUFFER) and row.VolRatio>=VOL_MIN): continue
  ei=i+1; eb=d.iloc[ei]; entry=float(eb.Open); stop=entry-STOP_ATR*float(row.ATR14)
  if entry<=0 or stop<=0 or stop>=entry: continue
  xi=min(ei+MAX_HOLD-1,len(d)-1); xp=float(d.iloc[xi].Close); reason="HORIZON_EXIT"
  for j in range(ei,xi+1):
   b=d.iloc[j]; op,lo,cl=float(b.Open),float(b.Low),float(b.Close)
   if op<=stop: xi,xp,reason=j,op,"STOP_GAP"; break
   if lo<=stop: xi,xp,reason=j,stop,"STOP"; break
   if cl<float(b.EMA50): xi,xp,reason=j,cl,"EMA50_EXIT"; break
  trades.append({"Symbol":symbol,"Signal Date":row.Date,"Entry Date":eb.Date,"Exit Date":d.iloc[xi].Date,
   "Raw Entry":entry,"Raw Stop":stop,"Raw Exit":xp,"Exit Reason":reason,
   "Holding Sessions":xi-ei+1,"Volume Ratio":float(row.VolRatio)})
 return trades

def benchmark(start,end):
 raw=yf.download("^CNX200",start=start.strftime("%Y-%m-%d"),end=(end+pd.Timedelta(days=2)).strftime("%Y-%m-%d"),auto_adjust=False,progress=False,threads=False)
 if raw is None or raw.empty: raise RuntimeError("No ^CNX200 benchmark data")
 if isinstance(raw.columns,pd.MultiIndex): raw.columns=raw.columns.get_level_values(0)
 if "Close" not in raw: raise RuntimeError("Benchmark has no Close")
 b=raw[["Close"]].dropna().copy()
 b.index=pd.to_datetime(b.index).tz_localize(None).normalize()
 b=b[~b.index.duplicated(keep="last")].sort_index(); b.index.name="Date"
 if len(b)<500: raise RuntimeError("Benchmark history too short")
 return b

def simulate(trades,bars,dates,config,stress):
 maxpos=config["max_positions"]; riskfrac=config["risk_per_trade_pct"]/100
 slip=stress["slippage_each_side_pct"]/100; cost=stress["round_trip_cost_pct"]/100
 cash=INITIAL; active={}; bydate={}
 for t in trades: bydate.setdefault(t["Entry Date"],[]).append(t)
 rows=[]; done=[]
 reject_capacity=reject_duplicate=reject_zero=0
 prevclose={}
 for date in dates:
  equity_open=cash+sum(p["units"]*prevclose.get(sym,p["entry"]) for sym,p in active.items())
  day=sorted(bydate.get(date,[]),key=lambda t:(-t["Volume Ratio"],t["Symbol"]))
  for t in day:
   if t["Symbol"] in active: reject_duplicate+=1; continue
   if len(active)>=maxpos: reject_capacity+=1; continue
   entry=t["Raw Entry"]*(1+slip); stop=t["Raw Stop"]*(1+slip)
   risk=entry-stop
   if risk<=0 or equity_open<=0: reject_zero+=1; continue
   units=min(math.floor(equity_open*riskfrac/risk),math.floor((equity_open/maxpos)/entry),math.floor(cash/entry))
   if units<1: reject_zero+=1; continue
   cash-=units*entry
   active[t["Symbol"]]={**t,"entry":entry,"stop":stop,"units":units}
  for sym in list(active):
   p=active[sym]
   if p["Exit Date"]==date:
    exitfill=p["Raw Exit"]*(1-slip)
    proceeds=p["units"]*exitfill-p["units"]*p["entry"]*cost
    cash+=proceeds; pnl=proceeds-p["units"]*p["entry"]
    done.append({**p,"Exit Fill":exitfill,"Net PnL":pnl,"Net Return Pct":pnl/(p["units"]*p["entry"])*100})
    del active[sym]
  marked={}
  for sym,p in active.items():
   frame=bars[sym]; px=float(frame.loc[date,"Close"]) if date in frame.index else prevclose.get(sym,p["entry"])
   marked[sym]=px
  eq=cash+sum(active[s]["units"]*px for s,px in marked.items())
  rows.append({"Date":date,"Equity":eq,"Cash":cash,"OpenPositions":len(active),
   "Exposure Pct":(eq-cash)/eq*100 if eq>0 else 0})
  for sym,frame in bars.items():
   if date in frame.index: prevclose[sym]=float(frame.loc[date,"Close"])
 equity=pd.DataFrame(rows)
 return equity,done,{"Rejected Full Capacity":reject_capacity,"Rejected Same Symbol Active":reject_duplicate,"Rejected Zero Units":reject_zero}

def summarize(eq,done,config,stress,lookback,bench,rejects):
 v=eq.Equity.astype(float); daily=v.pct_change().dropna()
 years=max((eq.Date.max()-eq.Date.min()).days/365.25,0.01)
 cagr=((v.iloc[-1]/INITIAL)**(1/years)-1)*100 if v.iloc[-1]>0 else -100
 dd=(v/v.cummax()-1).min()*100
 pnl=pd.Series([t["Net PnL"] for t in done],dtype=float)
 gw=pnl[pnl>0].sum(); gl=abs(pnl[pnl<0].sum())
 bc=bench.reindex(eq.Date).ffill().bfill().Close.astype(float)
 by=max((eq.Date.max()-eq.Date.min()).days/365.25,0.01)
 return {**{"Lookback":lookback},**config,**stress,**rejects,
  "Final Equity":round(float(v.iloc[-1]),2),"Total Return Pct":round((v.iloc[-1]/INITIAL-1)*100,2),
  "CAGR Pct":round(float(cagr),2),"Max Drawdown Pct":round(float(dd),2),
  "Sharpe":round(float(daily.mean()/daily.std(ddof=1)*math.sqrt(252)),2) if len(daily)>1 and daily.std(ddof=1)>0 else None,
  "Trades Taken":len(done),"Win Rate Pct":round(float((pnl>0).mean()*100),2) if len(pnl) else 0,
  "Profit Factor":round(float(gw/gl),3) if gl>0 else None,
  "Average Open Positions":round(float(eq.OpenPositions.mean()),2),
  "Benchmark CAGR Pct":round(float((bc.iloc[-1]/bc.iloc[0])**(1/by)-1)*100,2),
  "Benchmark Max Drawdown Pct":round(float((bc/bc.cummax()-1).min()*100),2)}

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 files=sorted(INPUT.rglob("*_daily_history.csv"))
 syms=[p.name.replace("_daily_history.csv","").upper() for p in files]
 if len(files)!=EXPECTED or len(set(syms))!=EXPECTED: raise RuntimeError(f"Expected 200 unique files, found {len(files)} / {len(set(syms))}")
 bars={}; loaded={}; quality=[]
 for n,p in enumerate(files,1):
  sym=p.name.replace("_daily_history.csv","").upper()
  try:
   d=load_stock(p); bars[sym]=d.set_index("Date"); loaded[sym]=d
   quality.append({"Symbol":sym,"Status":"PASS","Candles":len(d),"First Date":d.Date.min(),"Last Date":d.Date.max(),"Error":""})
  except Exception as e: quality.append({"Symbol":sym,"Status":"FAIL","Candles":0,"Error":str(e)})
  print(f"[{n}/200] {sym}",flush=True)
 if len(bars)<150: raise RuntimeError(f"Only {len(bars)} usable symbols: {len(bars)}")
 start=min(x.index.min() for x in bars.values()); end=max(x.index.max() for x in bars.values())
 bench=benchmark(start,end)
 dates=sorted(set(bench.index).union(*[set(x.index) for x in bars.values()]))
 dates=[x for x in dates if bench.index.min()<=x<=bench.index.max()]
 summaries=[]; alltrades=[]; dailyrows=[]; traderecs=[]; coverage=[]
 for lname,lb in LOOKBACKS.items():
  candidates=[]
  eligible=0
  for sym,d in loaded.items():
   if len(d)>lb+2: eligible+=1
   candidates.extend(signals_for(sym,d,lb))
  if not candidates: raise RuntimeError(f"No signals for {lname}")
  for t in candidates: t["Lookback"]=lname
  alltrades.extend(candidates)
  coverage.append({"Lookback":lname,"Sessions":lb,"Eligible Symbols":eligible,"Candidate Signals":len(candidates)})
  for stress in STRESSES:
   for cfg in PORTFOLIOS:
    eq,done,rejects=simulate(candidates,bars,dates,cfg,stress)
    summaries.append(summarize(eq,done,cfg,stress,lname,bench,rejects))
    for r in eq.to_dict("records"): dailyrows.append({**r,"Lookback":lname,"Stress":stress["stress"],"Max Positions":cfg["max_positions"],"Risk Per Trade Pct":cfg["risk_per_trade_pct"]})
    for t in done: traderecs.append({**t,"Lookback":lname,"Stress":stress["stress"],"Max Positions":cfg["max_positions"],"Risk Per Trade Pct":cfg["risk_per_trade_pct"]})
    print(f"{lname} {stress['stress']} {cfg}: CAGR {summaries[-1]['CAGR Pct']}% PF {summaries[-1]['Profit Factor']}",flush=True)
 pd.DataFrame(coverage).to_csv(OUT/"lookback_coverage.csv",index=False)
 pd.DataFrame(quality).to_csv(OUT/"data_quality.csv",index=False)
 pd.DataFrame(alltrades).to_csv(OUT/"candidate_signals.csv",index=False)
 pd.DataFrame(summaries).to_csv(OUT/"portfolio_summary.csv",index=False)
 pd.DataFrame(dailyrows).to_csv(OUT/"daily_equity.csv",index=False)
 pd.DataFrame(traderecs).to_csv(OUT/"portfolio_trades.csv",index=False)
 bench.reset_index().to_csv(OUT/"nifty200_benchmark.csv",index=False)
 manifest={"version":"V4 multi-lookback portfolio robustness","created_utc":datetime.now(timezone.utc).isoformat(),
  "lookbacks_sessions":LOOKBACKS,"signal":"Prior rolling high; 1% close buffer; volume >=2x prior 20-session average.",
  "entry":"Next session open with configurable adverse entry slippage; one active position per symbol.",
  "exit":"2 ATR initial stop; gap-through stop at open; daily close below EMA50; or 250-session horizon. Adverse exit slippage applied.",
  "portfolio_configs":PORTFOLIOS,"stress_scenarios":STRESSES,"initial_capital_inr":INITIAL,
  "sizing":"Risk sizing uses slipped entry and adjusted initial stop; capped by equal slot capital and cash.",
  "costs":"Round-trip transaction cost deducted on exit as a percentage of slipped entry notional; slippage applied adversely on entry and exit.",
  "benchmark":"Yahoo Finance ^CNX200 close buy-and-hold.",
  "limitations":"Latest Nifty 200 constituent set only (survivorship bias); no point-in-time membership; benchmark may be price index; no tax/impact model; current daily bar exit engine assumes the V3 stop/EMA50 exit ordering.",
  "reporting":"Full-capacity, same-symbol-active, and zero-unit rejections are separate counters."}
 (OUT/"run_manifest.json").write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
 if len(quality)!=EXPECTED: raise RuntimeError("Not all stock files accounted for")
 print("V4 completed",flush=True)

if __name__=="__main__": main()
