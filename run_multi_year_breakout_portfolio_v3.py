from pathlib import Path
from datetime import datetime, timezone
import json
import math
import numpy as np
import pandas as pd
import yfinance as yf

INPUT_DIR = Path("historical_data_audit_results")
OUTPUT_DIR = Path("multi_year_breakout_results/v3")
EXPECTED_STOCKS = 200
LOOKBACK = 504
BUFFER = 0.01
VOLUME_MIN = 2.0
ATR_PERIOD = 14
STOP_ATR = 2.0
MAX_HOLD = 250
COST_PCT = 0.001
INITIAL_CAPITAL = 1_000_000.0
PORTFOLIOS = [
    {"max_positions": 5, "risk_per_trade_pct": 0.5},
    {"max_positions": 5, "risk_per_trade_pct": 1.0},
    {"max_positions": 10, "risk_per_trade_pct": 0.5},
    {"max_positions": 10, "risk_per_trade_pct": 1.0},
]

def load_stock(path):
    d = pd.read_csv(path)
    required = ["Date", "Open", "High", "Low", "Close", "Volume"]
    if any(c not in d.columns for c in required):
        raise ValueError("Missing OHLCV columns")
    d = d[required].copy()
    d["Date"] = pd.to_datetime(d.Date, errors="coerce").dt.normalize()
    for c in required[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna().sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)
    d = d[(d.Open > 0) & (d.High >= d[["Open", "Close", "Low"]].max(axis=1)) &
          (d.Low <= d[["Open", "Close", "High"]].min(axis=1)) & (d.Volume >= 0)].reset_index(drop=True)
    if len(d) < 1100:
        raise ValueError(f"Insufficient usable history: {len(d)}")
    d["EMA50"] = d.Close.ewm(span=50, adjust=False).mean()
    prev_close = d.Close.shift(1)
    tr = pd.concat([d.High-d.Low, (d.High-prev_close).abs(), (d.Low-prev_close).abs()], axis=1).max(axis=1)
    d["ATR14"] = tr.ewm(alpha=1/ATR_PERIOD, adjust=False).mean()
    d["VolAvg20"] = d.Volume.shift(1).rolling(20).mean()
    d["VolRatio"] = d.Volume / d.VolAvg20.replace(0, np.nan)
    d["PriorHigh2Y"] = d.High.shift(1).rolling(LOOKBACK, min_periods=LOOKBACK).max()
    return d

def build_trades(symbol, d):
    # Generate every fresh breakout signal independently of portfolio capacity.
    # A rejected signal must not suppress a later opportunity in the same stock.
    trades = []
    for i in range(1, len(d)-1):
        row = d.iloc[i]
        level = row.PriorHigh2Y
        prior_row = d.iloc[i-1]
        prior_level = prior_row.PriorHigh2Y
        if pd.isna(level) or pd.isna(prior_level) or pd.isna(row.VolRatio) or pd.isna(row.ATR14):
            continue
        threshold = level * (1 + BUFFER)
        prior_threshold = prior_level * (1 + BUFFER)
        fresh_breakout = row.Close > threshold and prior_row.Close <= prior_threshold
        if not fresh_breakout or row.VolRatio < VOLUME_MIN:
            continue
        entry_i = i + 1
        entry_bar = d.iloc[entry_i]
        entry = float(entry_bar.Open)
        stop = entry - STOP_ATR * float(row.ATR14)
        if entry <= 0 or stop <= 0 or stop >= entry:
            continue
        exit_i = min(entry_i + MAX_HOLD - 1, len(d)-1)
        exit_price, reason = float(d.iloc[exit_i].Close), "HORIZON_EXIT"
        for j in range(entry_i, exit_i+1):
            bar = d.iloc[j]
            op, lo, cl = float(bar.Open), float(bar.Low), float(bar.Close)
            if op <= stop:
                exit_i, exit_price, reason = j, op, "STOP_GAP"
                break
            if lo <= stop:
                exit_i, exit_price, reason = j, stop, "STOP"
                break
            if cl < float(bar.EMA50):
                exit_i, exit_price, reason = j, cl, "EMA50_EXIT"
                break
        trade = {
            "Symbol": symbol, "Signal Date": row.Date, "Entry Date": entry_bar.Date,
            "Exit Date": d.iloc[exit_i].Date, "Entry": entry, "Stop": stop,
            "Exit": exit_price, "Exit Reason": reason,
            "Holding Sessions": exit_i-entry_i+1, "Volume Ratio": float(row.VolRatio)
        }
        trades.append(trade)
    return trades

def benchmark_data(start_date, end_date):
    raw = yf.download("^CNX200", start=start_date.strftime("%Y-%m-%d"),
                      end=(end_date + pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
                      auto_adjust=False, progress=False, threads=False)
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no ^CNX200 benchmark history")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    if "Close" not in raw.columns:
        raise RuntimeError("Nifty 200 benchmark response has no Close column")
    b = raw[["Close"]].dropna().copy()
    b.index = pd.to_datetime(b.index).tz_localize(None).normalize()
    b = b[~b.index.duplicated(keep="last")].sort_index()
    b.index.name = "Date"
    if len(b) < 500:
        raise RuntimeError(f"Nifty 200 benchmark history too short: {len(b)} rows")
    return b

def metrics(equity, trades, config, benchmark):
    values = equity.Equity.astype(float)
    daily = values.pct_change().dropna()
    years = max((equity.Date.max()-equity.Date.min()).days/365.25, 0.01)
    total = (values.iloc[-1]/INITIAL_CAPITAL-1)*100
    cagr = ((values.iloc[-1]/INITIAL_CAPITAL)**(1/years)-1)*100 if values.iloc[-1] > 0 else -100
    peak = values.cummax()
    dd = (values/peak-1)*100
    vol = daily.std(ddof=1)*math.sqrt(252)*100 if len(daily)>1 else np.nan
    sharpe = (daily.mean()/daily.std(ddof=1)*math.sqrt(252)) if len(daily)>1 and daily.std(ddof=1)>0 else np.nan
    pnl = pd.Series([t["Net PnL"] for t in trades], dtype=float)
    gross_win = pnl[pnl>0].sum()
    gross_loss = abs(pnl[pnl<0].sum())
    bclose = benchmark.reindex(equity.Date).ffill().bfill()
    bvals = bclose.Close.astype(float)
    byears = max((equity.Date.max()-equity.Date.min()).days/365.25, 0.01)
    bcagr = ((bvals.iloc[-1]/bvals.iloc[0])**(1/byears)-1)*100
    bdd = (bvals/bvals.cummax()-1).min()*100
    return {
        **config, "Initial Capital": INITIAL_CAPITAL, "Final Equity": round(values.iloc[-1],2),
        "Total Return Pct": round(total,2), "CAGR Pct": round(cagr,2),
        "Max Drawdown Pct": round(float(dd.min()),2), "Annual Volatility Pct": round(float(vol),2) if pd.notna(vol) else None,
        "Sharpe": round(float(sharpe),2) if pd.notna(sharpe) else None,
        "Trades Taken": len(trades), "Win Rate Pct": round((pnl>0).mean()*100,2) if len(pnl) else 0,
        "Profit Factor": round(float(gross_win/gross_loss),3) if gross_loss>0 else None,
        "Average Net Trade PnL": round(float(pnl.mean()),2) if len(pnl) else 0,
        "Signals Rejected Capacity": int(equity.attrs.get("rejected_capacity",0)),
        "Average Open Positions": round(float(equity.OpenPositions.mean()),2),
        "Benchmark": "NIFTY 200 (^CNX200) buy-and-hold",
        "Benchmark CAGR Pct": round(float(bcagr),2), "Benchmark Max Drawdown Pct": round(float(bdd),2)
    }

def run_portfolio(all_trades, bars, dates, benchmark, config):
    max_pos = config["max_positions"]
    risk_frac = config["risk_per_trade_pct"]/100
    cash = INITIAL_CAPITAL
    active = {}
    candidates = {}
    for t in all_trades:
        candidates.setdefault(t["Entry Date"], []).append(t)
    rows, completed = [], []
    rejected = 0
    previous_closes = {}
    for date in dates:
        # New orders are entered at today's open. Positions exiting today still occupy
        # a slot until the end of the session, a conservative capacity assumption.
        equity_at_open = cash + sum(p["units"]*previous_closes.get(sym,p["Entry"]) for sym,p in active.items())
        day_candidates = sorted(candidates.get(date, []), key=lambda x:(-x["Volume Ratio"], x["Symbol"]))
        for t in day_candidates:
            if len(active) >= max_pos or t["Symbol"] in active:
                rejected += 1
                continue
            risk_per_share = t["Entry"] - t["Stop"]
            if risk_per_share <= 0 or equity_at_open <= 0:
                continue
            risk_budget = equity_at_open * risk_frac
            risk_units = math.floor(risk_budget/risk_per_share)
            slot_capital = equity_at_open/max_pos
            capital_units = math.floor(slot_capital/t["Entry"])
            cash_units = math.floor(cash/t["Entry"])
            units = max(0, min(risk_units, capital_units, cash_units))
            if units < 1:
                continue
            cash -= units*t["Entry"]
            active[t["Symbol"]] = {**t, "units":units}
        # Close positions at their simulated exit price; remaining positions marked
        # to the day's close. Costs are deducted once per completed round trip.
        for sym in list(active):
            p = active[sym]
            if p["Exit Date"] == date:
                proceeds = p["units"]*p["Exit"] - p["units"]*p["Entry"]*COST_PCT
                cash += proceeds
                pnl = proceeds - p["units"]*p["Entry"]
                completed.append({**p, "Units":p["units"], "Net PnL":pnl,
                                  "Net Return Pct":pnl/(p["units"]*p["Entry"])*100})
                del active[sym]
        close_values = {}
        for sym,p in active.items():
            frame = bars[sym]
            if date in frame.index:
                px = float(frame.loc[date,"Close"])
            else:
                px = previous_closes.get(sym,p["Entry"])
            close_values[sym] = px
        equity_value = cash + sum(active[sym]["units"]*px for sym,px in close_values.items())
        rows.append({"Date":date,"Equity":equity_value,"Cash":cash,
                     "OpenPositions":len(active),"Exposure Pct":(equity_value-cash)/equity_value*100 if equity_value>0 else 0})
        for sym in bars:
            if date in bars[sym].index:
                previous_closes[sym] = float(bars[sym].loc[date,"Close"])
    equity = pd.DataFrame(rows)
    equity.attrs["rejected_capacity"] = rejected
    return equity, completed

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(INPUT_DIR.rglob("*_daily_history.csv"))
    symbols = [p.name.replace("_daily_history.csv","").upper() for p in files]
    if len(files)!=EXPECTED_STOCKS or len(set(symbols))!=EXPECTED_STOCKS:
        raise RuntimeError(f"Expected 200 unique daily files; found {len(files)} / {len(set(symbols))}")
    bars, candidates, quality = {}, [], []
    for n,path in enumerate(files,1):
        sym = path.name.replace("_daily_history.csv","").upper()
        try:
            d = load_stock(path)
            indexed = d.set_index("Date")
            bars[sym] = indexed
            new = build_trades(sym,d)
            candidates.extend(new)
            quality.append({"Symbol":sym,"Status":"PASS","Candles":len(d),"Signals":len(new),
                            "First Date":d.Date.min(),"Last Date":d.Date.max(),"Error":""})
        except Exception as exc:
            quality.append({"Symbol":sym,"Status":"FAIL","Candles":0,"Signals":0,"Error":str(exc)})
        print(f"[{n}/200] {sym}",flush=True)
    if len(bars)<150:
        raise RuntimeError(f"Only {len(bars)} stocks have adequate history")
    trade_df = pd.DataFrame(candidates)
    if trade_df.empty:
        raise RuntimeError("No breakout trades generated")
    trade_df["Entry Date"] = pd.to_datetime(trade_df["Entry Date"]).dt.normalize()
    trade_df["Exit Date"] = pd.to_datetime(trade_df["Exit Date"]).dt.normalize()
    trade_df["Signal Date"] = pd.to_datetime(trade_df["Signal Date"]).dt.normalize()
    first = min(x.index.min() for x in bars.values())
    last = max(x.index.max() for x in bars.values())
    bench = benchmark_data(first,last)
    all_dates = sorted(set(bench.index).union(*[set(x.index) for x in bars.values()]))
    all_dates = [d for d in all_dates if bench.index.min() <= d <= bench.index.max()]
    summaries, daily_frames, portfolio_trades = [], [], []
    for config in PORTFOLIOS:
        equity, done = run_portfolio(candidates,bars,all_dates,bench,config)
        equity["Max Positions"] = config["max_positions"]
        equity["Risk Per Trade Pct"] = config["risk_per_trade_pct"]
        daily_frames.append(equity)
        for t in done:
            portfolio_trades.append({**t,"Max Positions":config["max_positions"],
                                     "Risk Per Trade Pct":config["risk_per_trade_pct"]})
        summaries.append(metrics(equity,done,config,bench))
    trade_df.to_csv(OUTPUT_DIR/"candidate_trades.csv",index=False)
    pd.DataFrame(quality).to_csv(OUTPUT_DIR/"data_quality.csv",index=False)
    pd.DataFrame(summaries).to_csv(OUTPUT_DIR/"portfolio_summary.csv",index=False)
    pd.concat(daily_frames,ignore_index=True).to_csv(OUTPUT_DIR/"daily_equity.csv",index=False)
    pd.DataFrame(portfolio_trades).to_csv(OUTPUT_DIR/"portfolio_trades.csv",index=False)
    bench.reset_index().to_csv(OUTPUT_DIR/"nifty200_benchmark.csv",index=False)
    manifest = {
        "version":"V3 portfolio simulation","created_utc":datetime.now(timezone.utc).isoformat(),
        "universe":"Latest historical-audit Nifty 200 constituent file set; historical membership not reconstructed.",
        "signal":"2-year prior high, 1% close breakout buffer, volume >=2x prior 20-day average.",
        "entry":"Next session open; one active position per stock.",
        "exit":"2 ATR initial stop, daily close below EMA50, or 250-session maximum.",
        "portfolio_configs":PORTFOLIOS,"initial_capital_inr":INITIAL_CAPITAL,
        "sizing":"Risk-based shares using 0.5% or 1% equity risk per trade, capped at equal slot allocation and available cash.",
        "capacity_rule":"New entries are ranked by signal-day volume ratio descending; positions exiting today continue to occupy a slot until session end.",
        "cost":"0.10% of entry notional deducted per completed round trip.",
        "benchmark":"Yahoo Finance ^CNX200 Nifty 200 close, buy-and-hold over the same dates.",
        "limitations":"Current constituents create survivorship bias; Yahoo index series may be price return rather than total return; no slippage, taxes, or liquidity constraints; ranking same-day signals by volume ratio is a deterministic portfolio assumption."
    }
    (OUTPUT_DIR/"run_manifest.json").write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
    if len(quality)!=EXPECTED_STOCKS:
        raise RuntimeError("Not all stock files accounted for")
    print(json.dumps(summaries,indent=2),flush=True)

if __name__=="__main__":
    main()
