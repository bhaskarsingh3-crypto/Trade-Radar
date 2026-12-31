"""Fetch current Nifty 200 daily history for research, not point-in-time membership."""
import argparse
import time
from pathlib import Path
import pandas as pd
from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--days",type=int,default=1900)
    p.add_argument("--output",default="momentum_ranking_input.csv")
    args=p.parse_args()
    kite,_=connect_zerodha()
    if kite is None: raise RuntimeError("Zerodha connection failed")
    symbols=list(get_nifty200_stocks())
    frames=[]; errors=[]
    for i,s in enumerate(symbols):
        try:
            token=get_instrument_token(kite,s)
            raw=get_historical_data(kite,token,interval="day",days=args.days,symbol=s) if token else []
            d=pd.DataFrame(raw)
            if d.empty: raise ValueError("No data")
            d["date"]=pd.to_datetime(d.date,utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None).dt.normalize()
            d["symbol"]=s
            frames.append(d)
        except Exception as e:
            errors.append((s,str(e)))
        print(f"{i+1}/{len(symbols)} {s}",flush=True)
        time.sleep(.4)
    if not frames: raise RuntimeError("No historical data returned")
    d=pd.concat(frames,ignore_index=True)
    # Never use an incomplete current session; retain completed historical sessions.
    now=pd.Timestamp.now(tz="Asia/Kolkata")
    if now.strftime("%H:%M")<"15:45":
        d=d[d.date<pd.Timestamp(now.date())]
    d.to_csv(args.output,index=False)
    pd.DataFrame(errors,columns=["symbol","error"]).to_csv("momentum_ranking_download_errors.csv",index=False)
    print(f"Rows {len(d)}; symbols {d.symbol.nunique()}; errors {len(errors)}")

if __name__=="__main__": main()
