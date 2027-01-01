"""Research only: monthly ranking comparison, not the live scanner.
Input CSV: symbol,date,open,close (daily adjusted OHLC; optional high,low).
Current universe input is biased unless historical membership is supplied.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

WEIGHTS = {"A": {6:.5,12:.5}, "B": {1:.2,6:.4,12:.4},
           "C": {3:.2,6:.4,12:.4}, "D": {3:.3,6:.4,12:.3}}

def prepare(raw):
    d=raw.copy()
    d["date"]=pd.to_datetime(d.date)
    d["symbol"]=d.symbol.astype(str)
    d=d.sort_values(["symbol","date"])
    if d.duplicated(["symbol","date"]).any():
        raise ValueError("Duplicate symbol/date")
    for c in ["open","close"]:
        d[c]=pd.to_numeric(d[c],errors="raise")
        if (d[c]<=0).any(): raise ValueError("Nonpositive price")
    d["period"]=d.date.dt.to_period("M")
    return d

def features(d):
    out=[]
    for sym,x in d.groupby("symbol"):
        x=x.copy()
        x["ma50"]=x.close.rolling(50).mean()
        x["ma200"]=x.close.rolling(200).mean()
        x["ma150"]=x.close.rolling(150).mean()
        x["rising50"]=x.ma50>x.ma50.shift(20)
        x["rising200"]=x.ma200>x.ma200.shift(20)
        x["ema20"]=x.close.ewm(span=20,adjust=False).mean()
        x["weekly50"]=x.set_index("date").close.resample("W-FRI").last().ewm(span=50,adjust=False,min_periods=50).mean().reindex(x.date,method="ffill").to_numpy()
        x["vol"]=np.log(x.close/x.close.shift()).rolling(252,min_periods=252).std()*np.sqrt(252)
        m=x.groupby("period").tail(1).copy()
        px=m.set_index("period").close
        for h in (1,3,6,12):
            m[f"r{h}"]=m.close.to_numpy()/px.reindex(m.period-h).to_numpy()-1
            m[f"a{h}"]=m[f"r{h}"]/m.vol
        out.append((x,m))
    return out

def run(raw, cost=.0025):
    d=prepare(raw); parts=features(d)
    monthly=pd.concat([m for _,m in parts])
    daily=pd.concat([x for x,_ in parts]).set_index(["date","symbol"])
    calendar=pd.Index(sorted(d.date.unique()))
    periods=pd.PeriodIndex(sorted(monthly.period.unique()))
    ranks=[]
    for p,g in monthly.groupby("period"):
        g=g.copy()
        g=g.dropna(subset=[f"a{h}" for h in (1,3,6,12)]).copy()
        if g.empty: continue
        for h in (1,3,6,12):
            a=g[f"a{h}"]
            sd=a.std(ddof=0)
            g[f"z{h}"]=(a-a.mean())/sd if sd>0 else 0
        for name,w in WEIGHTS.items():
            # Same eligible history across all strategies.
            v=g.dropna(subset=[f"r{h}" for h in (1,3,6,12)]).copy()
            v["score"]=sum(wt*v[f"z{h}"] for h,wt in w.items())
            v=v.sort_values(["score","r12","symbol"],ascending=[False,False,True])
            v["rank"]=range(1,len(v)+1)
            v["strategy"]=name
            ranks.append(v[["period","symbol","strategy","rank","score","r1","r3","r6","r12"]])
    if not ranks: raise ValueError("No valid monthly rankings")
    ranks=pd.concat(ranks)
    ranks["review"]=ranks.period+1
    lookup={(s,p):g.sort_values("rank") for (s,p),g in ranks.groupby(["strategy","review"])}
    equity=[]; trades=[]; selections=[]
    for name in WEIGHTS:
        cash=1.; positions={}; last=calendar[0]
        for i,date in enumerate(calendar):
            day=daily.xs(date,level="date")
            if set(positions)-set(day.index):
                raise ValueError(f"Missing held-symbol price on {date}; verify delisting or suspension")
            # Orders decided from previous close execute at current open.
            if i:
                prev=daily.xs(last,level="date")
                if set(positions)-set(prev.index):
                    raise ValueError(f"Missing prior price on {last}")
                # Weekly exit confirmation: evaluate only the last completed
                # trading session of the prior week, then execute next session.
                new_week = pd.Timestamp(date).to_period("W-FRI") != pd.Timestamp(last).to_period("W-FRI")
                if new_week:
                    for sym in list(positions):
                        if sym in prev.index and sym in day.index:
                            q,entry,entrydate=positions[sym]
                            row=prev.loc[sym]
                            if pd.notna(row.weekly50) and row.close<row.weekly50:
                                proceeds=q*day.loc[sym,"open"]*(1-cost/2)
                                cash+=proceeds
                                trades.append((name,sym,entrydate,date,proceeds/entry-1))  # entry stores invested cash basis, not share price
                                del positions[sym]
                if pd.Timestamp(date).month!=pd.Timestamp(last).month or pd.Timestamp(date).year!=pd.Timestamp(last).year:
                    p=pd.Timestamp(date).to_period("M")
                    cohort=lookup.get((name,p))
                    if cohort is not None and cohort.period.iloc[0] != p-1: raise ValueError("Invalid review anchor")
                    if cohort is not None:
                        eligible=[]
                        for r in cohort.itertuples():
                            sym=r.symbol
                            if r.rank>30 or sym not in prev.index or sym not in day.index: continue
                            a=prev.loc[sym]
                            if min(r.r6,r.r12)<=0 or not (a.close>a.ma50>a.ma150>a.ma200 and a.rising50 and a.rising200): continue
                            if a.close/a.ema20-1>0.10: continue
                            eligible.append(sym)
                            if len(eligible)==2: break
                        for sym in eligible:
                            selections.append((name,date,sym))
                        candidates=[s for s in eligible if s not in positions]
                        slots=2-len(positions)
                        candidates=candidates[:slots]
                        budget=cash/slots if slots else 0
                        for sym in candidates:
                            op=day.loc[sym,"open"]
                            q=budget*(1-cost/2)/op
                            cash-=budget
                            positions[sym]=(q,budget,date)
            val=cash+sum(q*day.loc[s,"close"] for s,(q,_,_) in positions.items() if s in day.index)
            equity.append((name,date,val))
            last=date
    eq=pd.DataFrame(equity,columns=["strategy","date","equity"])
    tr=pd.DataFrame(trades,columns=["strategy","symbol","entry","exit","return"])
    sel=pd.DataFrame(selections,columns=["strategy","date","symbol"])
    return eq,tr,sel,ranks

def main():
    p=argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--output",default="momentum_ranking_results")
    p.add_argument("--cost",type=float,default=.0025)
    args=p.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    eq,tr,sel,ranks=run(pd.read_csv(args.input),args.cost)
    summary=[]
    for name,g in eq.groupby("strategy"):
        e=g.equity
        years=(g.date.iloc[-1]-g.date.iloc[0]).days/365.25
        if years<=0: raise ValueError("Insufficient simulation period")
        dd=e/e.cummax()-1
        t=tr[tr.strategy==name]
        wins=t.loc[t["return"]>0,"return"].sum()
        losses=-t.loc[t["return"]<0,"return"].sum()
        summary.append(dict(strategy=name,cagr=(e.iloc[-1]/e.iloc[0])**(1/years)-1,
            max_drawdown=dd.min(),trades=len(t),win_rate=(t["return"]>0).mean(),
            profit_factor=wins/losses if losses else np.nan))
    pd.DataFrame(summary).to_csv(out/"summary.csv",index=False)
    eq.to_csv(out/"equity.csv",index=False)
    tr.to_csv(out/"trades.csv",index=False)
    sel.to_csv(out/"selections.csv",index=False)
    ranks.to_csv(out/"rankings.csv",index=False)
    (out/"limitations.txt").write_text("Research prototype. Input must be point-in-time, adjusted and include a common exchange calendar. Current constituents imply survivorship bias. Verify final session completeness and delisted-price coverage. Weekly EMA uses Friday-labelled bars and needs exchange-calendar validation. No automatic orders.")
    print(pd.DataFrame(summary).to_string(index=False))

if __name__=="__main__": main()
