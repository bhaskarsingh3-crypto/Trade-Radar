import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path("research_output")
COST = 0.005
frames = {}
breadth_parts = []
for path in sorted(ROOT.glob("*_daily_history.csv")):
    d = pd.read_csv(path)
    d.columns = d.columns.str.lower()
    need = {"date", "open", "high", "low", "close", "volume"}
    if not need.issubset(d.columns):
        continue
    d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.normalize()
    for col in need - {"date"}:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=list(need)).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    if len(d) < 220 or (d[["open","high","low","close"]] <= 0).any().any():
        continue
    c,h,l,v,o = (d[k] for k in ("close","high","low","volume","open"))
    e20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
    e50 = c.ewm(span=50, adjust=False, min_periods=50).mean()
    e200 = c.ewm(span=200, adjust=False, min_periods=200).mean()
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    # Wilder-style RSI and ADX filters for signal-quality experiments.
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    up_move, down_move = h.diff(), -l.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    trend = (c > e50) & (e50 > e200) & (e50 > e50.shift(10))
    hh = h.shift().rolling(20).max()
    vol = v > v.shift().rolling(20).mean()
    pullback = trend & (l <= e20) & (c > e20) & (c > c.shift())
    signals = {
        "breakout_volume": trend & (c > hh) & (c.shift() <= hh.shift()) & vol,
        "trend_pullback": pullback,
        "trend_pullback_rsi50": pullback & (rsi >= 50) & (rsi > rsi.shift()),
        "trend_pullback_rsi55": pullback & (rsi >= 55) & (rsi > rsi.shift()),
        "trend_pullback_adx20": pullback & (adx >= 20) & (adx > adx.shift()),
        "trend_pullback_rsi50_adx20": pullback & (rsi >= 50) & (rsi > rsi.shift()) & (adx >= 20) & (adx > adx.shift()),
        "breakout_retest": trend & (l <= hh.shift(5)*1.02) & (l >= hh.shift(5)*.95) & (c > hh.shift(5)) & (c > c.shift()),
        "early_momentum": trend & (c > c.shift(10)*1.08) & (c.shift(10) > c.shift(20)*.97) & (c.shift(10) < c.shift(20)*1.04) & vol,
    }
    frames[path.stem.replace("_daily_history","")] = (d, atr, signals, e200)
    breadth_parts.append(pd.DataFrame({"date":d.date, "above200":(c>e200).astype(float)}))

if not frames:
    raise RuntimeError("No valid daily histories found")
breadth = pd.concat(breadth_parts).groupby("date").above200.mean().sort_index()
rows = []
for symbol, (d, atr, signals, e200) in frames.items():
    for strategy, sig in signals.items():
        for market_filter in (False, True):
            allowed = sig.fillna(False)
            if market_filter:
                allowed = allowed & d.date.map(breadth).ge(0.50)
            # Generate each holding horizon independently. A 40-session exit
            # must not suppress a valid 60-session signal (or vice versa).
            for max_hold in (10, 20, 30, 40, 60):
                last_exit = -1
                for i in np.flatnonzero(allowed.to_numpy()):
                    entry = i + 1
                    if entry <= last_exit or entry >= len(d):
                        continue
                    entry_price = float(d.open.iloc[entry])
                    atr_at_signal = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else np.nan
                    if not np.isfinite(entry_price) or entry_price <= 0 or not np.isfinite(atr_at_signal):
                        continue
                    stop = entry_price - 2.0*atr_at_signal
                    end = min(entry + max_hold, len(d)-1)
                    exit_i, exit_price = end, float(d.close.iloc[end])
                    for j in range(entry, end+1):
                        op, lo = float(d.open.iloc[j]), float(d.low.iloc[j])
                        if op <= stop:
                            exit_i, exit_price = j, op
                            break
                        if lo <= stop:
                            exit_i, exit_price = j, stop
                            break
                    net = exit_price/entry_price - 1.0 - COST
                    rows.append((symbol,strategy,"market50" if market_filter else "unfiltered",f"atr2_{max_hold}d",d.date.iloc[i],d.date.iloc[entry],d.date.iloc[exit_i],net))
                    last_exit = max(last_exit, exit_i)

            # Test fixed 3%, 4% and 5% profit targets against the same
            # 2x ATR protective stop. If stop and target are both touched
            # intraday, assume the stop filled first (conservative ordering).
            for target_pct in (0.03, 0.04, 0.05):
                for max_hold in (10, 20, 30, 40, 60):
                    last_exit = -1
                    for i in np.flatnonzero(allowed.to_numpy()):
                        entry = i + 1
                        if entry <= last_exit or entry >= len(d):
                            continue
                        entry_price = float(d.open.iloc[entry])
                        atr_at_signal = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else np.nan
                        if not np.isfinite(entry_price) or entry_price <= 0 or not np.isfinite(atr_at_signal):
                            continue
                        stop = entry_price - 2.0*atr_at_signal
                        target = entry_price * (1.0 + target_pct)
                        end = min(entry + max_hold, len(d)-1)
                        exit_i, exit_price = end, float(d.close.iloc[end])
                        for j in range(entry, end+1):
                            op, hi, lo = float(d.open.iloc[j]), float(d.high.iloc[j]), float(d.low.iloc[j])
                            if op <= stop:
                                exit_i, exit_price = j, op
                                break
                            if lo <= stop:
                                exit_i, exit_price = j, stop
                                break
                            if op >= target:
                                exit_i, exit_price = j, target
                                break
                            if hi >= target:
                                exit_i, exit_price = j, target
                                break
                        net = exit_price/entry_price - 1.0 - COST
                        rows.append((symbol,strategy,"market50" if market_filter else "unfiltered",f"atr2_tp{int(target_pct*100)}_{max_hold}d",d.date.iloc[i],d.date.iloc[entry],d.date.iloc[exit_i],net))
                        last_exit = max(last_exit, exit_i)
trades = pd.DataFrame(rows, columns=["symbol","strategy","filter","exit_rule","signal_date","entry_date","exit_date","net_return"])
if trades.empty:
    raise RuntimeError("No trades generated")
trades["period"] = np.select([trades.signal_date < "2022-01-01", trades.signal_date >= "2024-01-01"],["development","holdout"],default="validation")
def metrics(g):
    x=g.net_return
    losses=-x[x<0].sum()
    return pd.Series({"trades":len(x),"win_rate":(x>0).mean(),"mean_net":x.mean(),"median_net":x.median(),"profit_factor":x[x>0].sum()/losses if losses else np.nan,"worst_trade":x.min()})
trades.groupby(["period","strategy","filter","exit_rule"]).apply(metrics,include_groups=False).to_csv(ROOT/"advanced_summary.csv")
trades.to_csv(ROOT/"advanced_trades.csv",index=False)
breadth.rename("fraction_above_ema200").to_csv(ROOT/"market_breadth_proxy.csv")
print("Advanced tests complete. Breadth proxy is based on the available current-universe symbols and is subject to survivorship bias.")
print(pd.read_csv(ROOT/"advanced_summary.csv").query("period == 'holdout'").to_string(index=False))
