import pathlib, pandas as pd, numpy as np
root=pathlib.Path("research_output")
trades=[]
for f in sorted(root.glob("*_daily_history.csv")):
 d=pd.read_csv(f); d.columns=d.columns.str.lower()
 d["date"]=pd.to_datetime(d.date); d=d.drop_duplicates("date").sort_values("date").reset_index(drop=True)
 if d[["open","high","low","close"]].isna().any().any() or (d[["open","high","low","close"]]<=0).any().any(): continue
 c,h,l,v,o=[d[k] for k in ("close","high","low","volume","open")]
 e20=c.ewm(span=20,adjust=False,min_periods=20).mean(); e50=c.ewm(span=50,adjust=False,min_periods=50).mean(); e200=c.ewm(span=200,adjust=False,min_periods=200).mean()
 trend=(c>e50)&(e50>e200)&(e50>e50.shift(10))
 hh=h.shift().rolling(20).max(); vol=v>v.shift().rolling(20).mean()
 signals={"breakout_volume":trend&(c>hh)&(c.shift()<=hh.shift())&vol,
 "trend_pullback":trend&(l<=e20)&(c>e20)&(c>c.shift()),
 "breakout_retest":trend&(l<=hh.shift(5)*1.02)&(l>=hh.shift(5)*.95)&(c>hh.shift(5))&(c>c.shift()),
 "early_momentum":trend&(c>c.shift(10)*1.08)&(c.shift(10)>c.shift(20)*.97)&(c.shift(10)<c.shift(20)*1.04)&vol}
 for strategy,sig in signals.items():
  for rule in ("20d","40d","60d","ema20","ema50","stop8_40d"):
   last=-1
   for i in np.flatnonzero(sig.fillna(False)):
    ent=i+1
    if ent<=last or ent+60>=len(d): continue
    price=o.iloc[ent]; end=ent+({"20d":20,"40d":40}.get(rule,60))
    j=end; xp=c.iloc[j]
    if rule in ("ema20","ema50"):
     ema=e20 if rule=="ema20" else e50
     for k in range(ent,end):
      if c.iloc[k]<ema.iloc[k]: j=k+1; xp=o.iloc[j]; break
    if rule=="stop8_40d":
     end=ent+40; j=end; xp=c.iloc[j]; stop=price*.92
     for k in range(ent,end+1):
      if o.iloc[k]<=stop: j=k; xp=o.iloc[k]; break
      if l.iloc[k]<=stop: j=k; xp=stop; break
    last=j
    trades.append((f.stem.replace("_daily_history",""),strategy,rule,d.date.iloc[i],d.date.iloc[ent],d.date.iloc[j],xp/price-1-.005))
t=pd.DataFrame(trades,columns=["symbol","strategy","exit_rule","signal_date","entry_date","exit_date","net_return"])
if t.empty: raise RuntimeError("No eligible trades")
t["period"]=np.select([t.exit_date<"2022-01-01",t.signal_date>="2024-01-01",t.signal_date>="2022-01-01"],["development","holdout","validation"],default="boundary")
t=t[t.period!="boundary"].copy(); t["year"]=t.entry_date.dt.year
def metrics(g):
 x=g.net_return
 return pd.Series({"trades":len(x),"win_rate":(x>0).mean(),"mean_net":x.mean(),"median_net":x.median(),"profit_factor":x[x>0].sum()/-x[x<0].sum() if (x<0).any() else np.nan,"worst_trade":x.min()})
t.to_csv(root/"trades.csv",index=False)
t.groupby(["period","strategy","exit_rule"]).apply(metrics,include_groups=False).to_csv(root/"summary.csv")
t.groupby(["year","strategy","exit_rule"]).apply(metrics,include_groups=False).to_csv(root/"annual.csv")
pd.DataFrame({"metric":["symbols","min_date","max_date","cost","warning"],"value":[t.symbol.nunique(),t.entry_date.min(),t.exit_date.max(),.005,"Current universe; survivorship bias; trade-level only; no portfolio or index filter"]}).to_csv(root/"metadata.csv",index=False)
