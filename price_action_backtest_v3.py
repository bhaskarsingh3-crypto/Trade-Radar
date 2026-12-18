"""Independent V3 research: engulfing-volume exit comparison and concurrent portfolio simulation."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
from price_action_backtest_v2 import STOCKS, HISTORY_DAYS, DELAY, prepare
from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token

OUT = Path("price_action_v3_results")
COST_PCT = 0.25
MAX_SLOTS = 10
SETUP = "ENGULFING + VOLUME"
EXIT_MODES = ("FIXED_5", "FIXED_10", "EMA20_TWO_CLOSES")

def simulate_portfolio(frames, mode):
    """Daily mark-to-market portfolio; max 10 equal-weight concurrent positions."""
    dates = sorted(set().union(*(set(d.index) for d in frames.values())))
    cash_equity = 100.0
    positions = {}
    trades = []
    daily = []
    pending = {}
    for date in dates:
        # First process exits using today's OHLC; entries are at today's open.
        for sym, pos in list(positions.items()):
            d = frames[sym]
            if date not in d.index or date <= pos["entry_date"]:
                continue
            bar = d.loc[date]
            exit_px = None
            reason = None
            if float(bar.low) <= pos["stop"]:
                exit_px = min(pos["stop"], float(bar.open))
                reason = "STOP LOSS"
            else:
                pos["below_count"] = pos["below_count"] + 1 if float(bar.close) < float(bar.ema20) else 0
                age = (d.index.get_loc(date) - d.index.get_loc(pos["entry_date"]))
                if mode == "EMA20_TWO_CLOSES" and pos["below_count"] >= 2:
                    exit_px, reason = float(bar.close), "TWO CLOSES BELOW EMA20"
                elif mode == "FIXED_5" and age >= 5:
                    exit_px, reason = float(bar.close), "5 SESSION EXIT"
                elif mode == "FIXED_10" and age >= 10:
                    exit_px, reason = float(bar.close), "10 SESSION EXIT"
            if exit_px is not None:
                ret = (exit_px / pos["entry"] - 1) * 100 - COST_PCT
                proceeds = pos["capital"] * (1 + ret / 100)
                cash_equity += proceeds - pos["capital"]
                trades.append({"Symbol":sym,"Mode":mode,"Signal Date":pos["signal_date"],
                    "Entry Date":pos["entry_date"].date().isoformat(),"Exit Date":date.date().isoformat(),
                    "Entry":round(pos["entry"],2),"Exit":round(exit_px,2),"Stop":round(pos["stop"],2),
                    "Exit Reason":reason,"Net Return %":round(ret,4),"Capital Deployed":round(pos["capital"],4)})
                del positions[sym]
        # Mark current holdings to market at close.
        mtm = cash_equity
        for sym, pos in positions.items():
            d = frames[sym]
            if date in d.index:
                mtm += pos["capital"] * (float(d.loc[date].close) / pos["entry"] - 1)
        # Signals from prior completed session enter at today's open.
        candidates = pending.pop(date, [])
        for sym, signal_date, stop in sorted(candidates):
            if sym in positions or len(positions) >= MAX_SLOTS:
                continue
            bar = frames[sym].loc[date]
            entry = float(bar.open)
            if entry <= 0 or stop <= 0 or stop >= entry:
                continue
            capital = max(0.0, mtm) / MAX_SLOTS
            if capital <= 0:
                continue
            positions[sym] = {"entry":entry,"stop":stop,"capital":capital,
                              "entry_date":date,"signal_date":signal_date,"below_count":0}
            mtm -= capital
        # Recompute close equity including newly opened positions.
        equity = cash_equity
        for sym, pos in positions.items():
            d = frames[sym]
            if date in d.index:
                equity += pos["capital"] * (float(d.loc[date].close) / pos["entry"] - 1)
        daily.append({"Date":date.date().isoformat(),"Mode":mode,"Equity":equity,
                      "Open Positions":len(positions)})
        # Queue signals for next available session.
        for sym, d in frames.items():
            if date in d.index and bool(d.loc[date, SETUP]):
                idx = d.index.get_loc(date)
                if idx + 1 < len(d.index):
                    next_date = d.index[idx+1]
                    stop = float(d.loc[date].low) - 0.5 * float(d.loc[date].atr14)
                    pending.setdefault(next_date, []).append((sym,date.date().isoformat(),stop))
    # Close remaining positions at last available close.
    for sym, pos in list(positions.items()):
        d=frames[sym]; last=d.loc[d.index[-1]]
        ret=(float(last.close)/pos["entry"]-1)*100-COST_PCT
        trades.append({"Symbol":sym,"Mode":mode,"Signal Date":pos["signal_date"],
            "Entry Date":pos["entry_date"].date().isoformat(),"Exit Date":d.index[-1].date().isoformat(),
            "Entry":round(pos["entry"],2),"Exit":round(float(last.close),2),"Stop":round(pos["stop"],2),
            "Exit Reason":"END OF DATA","Net Return %":round(ret,4),"Capital Deployed":round(pos["capital"],4)})
    return pd.DataFrame(trades), pd.DataFrame(daily)

def main():
    OUT.mkdir(exist_ok=True)
    kite, _ = connect_zerodha()
    if kite is None:
        raise RuntimeError("Zerodha authentication failed; no scan started.")
    print("Zerodha authentication successful.", flush=True)
    frames, failed = {}, []
    for i, sym in enumerate(STOCKS, 1):
        print(f"[{i}/{len(STOCKS)}] {sym}", flush=True)
        try:
            token = get_instrument_token(kite, sym)
            if not token: raise RuntimeError("Instrument token not found")
            d = prepare(get_historical_data(kite, token, interval="day", days=HISTORY_DAYS))
            now = pd.Timestamp.now(tz="Asia/Kolkata")
            if now.hour < 15 or (now.hour == 15 and now.minute < 45):
                d = d[d.index.date < now.date()]
            if len(d) < 100: raise RuntimeError(f"Insufficient candles: {len(d)}")
            frames[sym] = d
        except Exception as exc:
            failed.append({"Symbol":sym,"Reason":str(exc)[:250]})
        time.sleep(DELAY)
    all_trades, all_daily, summary = [], [], []
    for mode in EXIT_MODES:
        trades, daily = simulate_portfolio(frames, mode)
        if not trades.empty: all_trades.append(trades)
        if not daily.empty:
            daily["Peak"] = daily.Equity.cummax()
            daily["Drawdown %"] = (daily.Equity / daily.Peak - 1) * 100
            all_daily.append(daily)
            summary.append({"Mode":mode,"Trades":len(trades),
                "Win Rate %":round((trades["Net Return %"]>0).mean()*100,2) if len(trades) else 0,
                "Average Net %":round(trades["Net Return %"].mean(),3) if len(trades) else 0,
                "Profit Factor":round(trades.loc[trades["Net Return %"]>0,"Net Return %"].sum() /
                    abs(trades.loc[trades["Net Return %"]<0,"Net Return %"].sum()),3)
                    if len(trades) and (trades["Net Return %"]<0).any() else np.nan,
                "Portfolio Max Drawdown %":round(daily["Drawdown %"].min(),2),
                "Ending Equity":round(daily.Equity.iloc[-1],2)})
    pd.concat(all_trades,ignore_index=True).to_csv(OUT/"trades.csv",index=False) if all_trades else None
    pd.concat(all_daily,ignore_index=True).to_csv(OUT/"daily_equity.csv",index=False) if all_daily else None
    pd.DataFrame(summary).to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(failed).to_csv(OUT/"failed_stocks.csv",index=False)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    print(f"Completed: {len(frames)}/{len(STOCKS)} stocks.",flush=True)

if __name__ == "__main__":
    main()
