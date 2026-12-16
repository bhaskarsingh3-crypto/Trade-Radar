from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd

INPUT_DIR = Path("historical_data_audit_results")
OUTPUT_DIR = Path("multi_year_breakout_results/v1")
EXPECTED_STOCKS = 200
LOOKBACKS = {"2Y": 504, "3Y": 756, "4Y": 1008}
BUFFERS = [0.00, 0.01]
VOLUME_THRESHOLDS = [1.5, 2.0]
TREND_FILTERS = ["NONE", "EMA50"]
ATR_PERIOD = 14
INITIAL_STOP_ATR = 2.0
MAX_HOLDING = 250
ROUND_TRIP_COST = 0.001

def prepare(raw):
    cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in cols if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    d = raw[cols].copy()
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
    for c in cols[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna().sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    d = d[(d.Open > 0) & (d.High >= d[["Open","Close","Low"]].max(axis=1)) &
          (d.Low <= d[["Open","Close","High"]].min(axis=1)) & (d.Volume >= 0)].reset_index(drop=True)
    if len(d) < 1100:
        raise ValueError(f"Insufficient usable history: {len(d)} rows")
    d["EMA20"] = d.Close.ewm(span=20, adjust=False).mean()
    d["EMA50"] = d.Close.ewm(span=50, adjust=False).mean()
    pc = d.Close.shift(1)
    tr = pd.concat([d.High-d.Low, (d.High-pc).abs(), (d.Low-pc).abs()], axis=1).max(axis=1)
    d["ATR14"] = tr.ewm(alpha=1/ATR_PERIOD, adjust=False).mean()
    d["VolAvg20"] = d.Volume.shift(1).rolling(20).mean()
    d["VolRatio"] = d.Volume / d.VolAvg20.replace(0, np.nan)
    for label, n in LOOKBACKS.items():
        # Prior rolling high excludes the current signal candle.
        d[f"PriorHigh_{label}"] = d.High.shift(1).rolling(n, min_periods=n).max()
    return d

def pf(x):
    wins=x[x>0].sum(); losses=abs(x[x<0].sum())
    return round(float(wins/losses),3) if losses>0 else np.nan

def simulate(d, symbol, i, label, n, buffer, vol_min, trend):
    entry_i=i+1
    if entry_i>=len(d): return None
    sig=d.iloc[i]; ent=d.iloc[entry_i]
    entry=float(ent.Open); atr=float(sig.ATR14)
    stop=entry-INITIAL_STOP_ATR*atr
    if entry<=0 or atr<=0 or stop<=0: return None
    end=min(entry_i+MAX_HOLDING-1,len(d)-1)
    exit_px=None; reason=None; exit_i=end; highest=entry; lowest=entry
    for j in range(entry_i,end+1):
        r=d.iloc[j]; op=float(r.Open); hi=float(r.High); lo=float(r.Low); cl=float(r.Close)
        highest=max(highest,hi); lowest=min(lowest,lo)
        if op<=stop: exit_px=op; reason="STOP_GAP"; exit_i=j; break
        if lo<=stop: exit_px=stop; reason="STOP"; exit_i=j; break
        if cl<r.EMA50: exit_px=cl; reason="EMA50_EXIT"; exit_i=j; break
    if exit_px is None:
        exit_px=float(d.iloc[end].Close); reason="HORIZON_EXIT"
    gross=(exit_px/entry-1)*100
    net=gross-ROUND_TRIP_COST*100
    risk=entry-stop
    return {"Symbol":symbol,"Lookback":label,"Lookback Sessions":n,"Buffer Pct":buffer*100,
      "Volume Threshold":vol_min,"Trend Filter":trend,"Signal Date":sig.Date,"Entry Date":ent.Date,
      "Exit Date":d.iloc[exit_i].Date,"Entry":round(entry,2),"Initial Stop":round(stop,2),
      "Exit":round(exit_px,2),"Exit Reason":reason,"Holding Sessions":exit_i-entry_i+1,
      "Volume Ratio":round(float(sig.VolRatio),2),"Gross Return Pct":round(gross,3),
      "Net Return Pct":round(net,3),"Net R":round((exit_px-entry)/risk-(entry*ROUND_TRIP_COST/risk),3),
      "MFE Pct":round((highest/entry-1)*100,3),"MAE Pct":round((lowest/entry-1)*100,3)}

def main():
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    files=sorted(INPUT_DIR.rglob("*_daily_history.csv"))
    symbols=[p.name.replace("_daily_history.csv","").upper() for p in files]
    if len(files)!=EXPECTED_STOCKS or len(set(symbols))!=EXPECTED_STOCKS:
        raise RuntimeError(f"Expected 200 unique daily files; found {len(files)} files / {len(set(symbols))} symbols. Refresh historical audit.")
    trades=[]; quality=[]; errors=[]
    for k,p in enumerate(files,1):
        sym=p.name.replace("_daily_history.csv","").upper()
        try:
            d=prepare(pd.read_csv(p)); before=len(trades)
            for label,n in LOOKBACKS.items():
              for buf in BUFFERS:
               for vmin in VOLUME_THRESHOLDS:
                for trend in TREND_FILTERS:
                 next_allowed=0
                 for i in range(len(d)-1):
                    level=d.iloc[i][f"PriorHigh_{label}"]
                    row=d.iloc[i]
                    if i<next_allowed or pd.isna(level) or pd.isna(row.VolRatio) or pd.isna(row.ATR14): continue
                    if row.Close <= level*(1+buf) or row.VolRatio < vmin: continue
                    if trend=="EMA50" and row.Close<=row.EMA50: continue
                    t=simulate(d,sym,i,label,n,buf,vmin,trend)
                    if t:
                        trades.append(t)
                        match=d.index[d.Date==t["Exit Date"]]
                        if len(match): next_allowed=int(match[0])+1
            quality.append({"Symbol":sym,"Status":"PASS","Candles":len(d),"Trades":len(trades)-before,
                            "First Date":d.Date.min(),"Last Date":d.Date.max(),"Error":""})
            print(f"[{k}/200] {sym}: {len(trades)-before} trades",flush=True)
        except Exception as e:
            errors.append({"Symbol":sym,"Error":str(e)})
            quality.append({"Symbol":sym,"Status":"FAIL","Candles":0,"Trades":0,"Error":str(e)})
            print(f"[{k}/200] {sym}: ERROR {e}",flush=True)
    td=pd.DataFrame(trades); qd=pd.DataFrame(quality)
    qd.to_csv(OUTPUT_DIR/"data_quality.csv",index=False)
    pd.DataFrame(errors).to_csv(OUTPUT_DIR/"stock_errors.csv",index=False)
    td.to_csv(OUTPUT_DIR/"all_trades.csv",index=False)
    if not td.empty:
        keys=["Lookback","Lookback Sessions","Buffer Pct","Volume Threshold","Trend Filter"]
        rows=[]
        for key,g in td.groupby(keys,dropna=False):
            r=g["Net Return Pct"]
            rows.append({**dict(zip(keys,key)),"Trades":len(g),"Win Rate Pct":round((r>0).mean()*100,2),
             "Average Net Return Pct":round(r.mean(),3),"Median Net Return Pct":round(r.median(),3),
             "Profit Factor":pf(r),"Average MFE Pct":round(g["MFE Pct"].mean(),3),
             "Average MAE Pct":round(g["MAE Pct"].mean(),3),
             "Average Holding Sessions":round(g["Holding Sessions"].mean(),1),
             "Winners 20 Pct Plus":round((r>=20).mean()*100,2)})
        pd.DataFrame(rows).sort_values(["Profit Factor","Average Net Return Pct"],ascending=False).to_csv(OUTPUT_DIR/"configuration_summary.csv",index=False)
        y=td.copy(); y["Exit Year"]=pd.to_datetime(y["Exit Date"]).dt.year
        y.groupby(["Lookback","Exit Year"]).agg(Trades=("Net Return Pct","size"),Win_Rate_Pct=("Net Return Pct",lambda x:round((x>0).mean()*100,2)),Average_Net_Return_Pct=("Net Return Pct","mean"),Profit_Factor=("Net Return Pct",pf)).reset_index().to_csv(OUTPUT_DIR/"yearly_summary.csv",index=False)
        td.sort_values("Net Return Pct",ascending=False).head(100).to_csv(OUTPUT_DIR/"top_100_trades.csv",index=False)
    manifest={"created_utc":datetime.now(timezone.utc).isoformat(),"universe_expected":200,"stocks_found":len(files),
      "stocks_passed":int((qd.Status=="PASS").sum()),"stocks_failed":int((qd.Status=="FAIL").sum()),
      "trades":len(td),"lookbacks_sessions":LOOKBACKS,"buffers_pct":[0,1],
      "volume_thresholds":[1.5,2.0],"trend_filters":["NONE","EMA50"],"entry":"Next session open after completed daily close breakout",
      "stop":"2 ATR below entry","exit":"EMA50 close exit or 250-session horizon","round_trip_cost_pct":0.1,
      "note":"Current Nifty 200 universe; survivorship bias possible. Historical constituent membership not reconstructed."}
    (OUTPUT_DIR/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2),flush=True)
    if len(qd)!=200: raise RuntimeError("Not all 200 symbols accounted for")

if __name__=="__main__": main()
