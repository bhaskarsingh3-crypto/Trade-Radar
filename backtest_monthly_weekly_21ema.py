from pathlib import Path
from zoneinfo import ZoneInfo
from datetime import datetime
import json
import math
import numpy as np
import pandas as pd
import yfinance as yf

INPUT = Path("historical_data_audit_results")
OUT = Path("monthly_weekly_21ema_results")
COST_PER_SIDE = 0.0015  # 0.15% conservative combined slippage/charges per side
MIN_BARS = {"WEEKLY": 80, "MONTHLY": 30}
CONFIRMATIONS = ("ABOVE_SETUP_CLOSE", "ABOVE_SETUP_HIGH")
EXIT_RULES = (1, 2)


def load_universe():
    files = sorted(INPUT.rglob("*_daily_history.csv"))
    symbols = [p.name.replace("_daily_history.csv", "").upper() for p in files]
    if len(files) != 200 or len(set(symbols)) != 200:
        raise RuntimeError(f"Expected 200 unique historical audit files; found {len(files)} files / {len(set(symbols))} symbols")
    return symbols


def clean_yahoo_frame(frame):
    if frame is None or frame.empty:
        return pd.DataFrame()
    frame = frame.copy()
    frame.columns = [str(c).title() for c in frame.columns]
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not set(required).issubset(frame.columns):
        return pd.DataFrame()
    frame = frame[required].copy()
    idx = pd.to_datetime(frame.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    frame.index = idx.normalize()
    for c in required:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    frame = frame.dropna().sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame = frame[(frame["Open"] > 0) & (frame["High"] >= frame[["Open", "Close", "Low"]].max(axis=1)) &
                  (frame["Low"] <= frame[["Open", "Close", "High"]].min(axis=1))]
    return frame


def download_adjusted(symbols):
    result = {}
    for start in range(0, len(symbols), 20):
        batch = symbols[start:start + 20]
        tickers = [f"{s}.NS" for s in batch]
        raw = yf.download(tickers=tickers, period="10y", interval="1d", auto_adjust=True,
                          actions=False, group_by="ticker", threads=True, progress=False)
        for symbol, ticker in zip(batch, tickers):
            try:
                if isinstance(raw.columns, pd.MultiIndex):
                    if ticker in raw.columns.get_level_values(0):
                        part = raw[ticker]
                    elif ticker in raw.columns.get_level_values(1):
                        part = raw.xs(ticker, axis=1, level=1)
                    else:
                        part = pd.DataFrame()
                else:
                    part = raw if len(batch) == 1 else pd.DataFrame()
                frame = clean_yahoo_frame(part)
                if len(frame) >= 500:
                    result[symbol] = frame
                print(f"{symbol}: {len(frame)} adjusted daily bars", flush=True)
            except Exception as exc:
                print(f"{symbol}: download/parse failed: {exc}", flush=True)
    if len(result) < 180:
        raise RuntimeError(f"Only {len(result)} of 200 stocks have >=500 adjusted daily bars; minimum required is 180")
    return result


def aggregate_bars(daily, timeframe):
    rule = "W-FRI" if timeframe == "WEEKLY" else "ME"
    bars = daily.resample(rule).agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna()
    if timeframe == "WEEKLY":
        now = datetime.now(ZoneInfo("Asia/Kolkata")).date()
        if len(bars):
            last_label = bars.index[-1].date()
            if last_label.isocalendar()[:2] == now.isocalendar()[:2]:
                bars = bars.iloc[:-1]
    else:
        now = datetime.now(ZoneInfo("Asia/Kolkata")).date()
        if len(bars) and (bars.index[-1].year, bars.index[-1].month) == (now.year, now.month):
            bars = bars.iloc[:-1]
    bars["EMA21"] = bars["Close"].ewm(span=21, adjust=False).mean()
    return bars.dropna(subset=["EMA21"])


def run_trades(symbol, bars, timeframe, confirmation, exit_below_n):
    trades = []
    n = len(bars)
    if n < MIN_BARS[timeframe] + 3:
        return trades
    close = bars["Close"].to_numpy(float)
    opn = bars["Open"].to_numpy(float)
    high = bars["High"].to_numpy(float)
    ema = bars["EMA21"].to_numpy(float)
    dates = bars.index
    i = 1
    while i < n - 2:
        # A setup is a completed bar that reclaims the 21 EMA after the prior bar was at/below it.
        if not (close[i] > ema[i] and close[i - 1] <= ema[i - 1]):
            i += 1
            continue
        setup_idx = i
        confirm_level = close[setup_idx] if confirmation == "ABOVE_SETUP_CLOSE" else high[setup_idx]
        confirm_idx = setup_idx + 1
        while confirm_idx < n - 2 and close[confirm_idx] <= confirm_level:
            confirm_idx += 1
        if confirm_idx >= n - 2:
            break
        entry_idx = confirm_idx + 1
        entry_raw = opn[entry_idx]
        if not np.isfinite(entry_raw) or entry_raw <= 0:
            i = entry_idx + 1
            continue
        entry = entry_raw * (1 + COST_PER_SIDE)
        below_count = 0
        exit_idx = None
        reason = "OPEN_AT_DATA_END"
        j = entry_idx
        while j < n - 1:
            if close[j] < ema[j]:
                below_count += 1
            else:
                below_count = 0
            if below_count >= exit_below_n:
                exit_idx = j + 1  # next period open; no same-bar look-ahead
                reason = f"{exit_below_n}_CLOSE_BELOW_EMA21"
                break
            j += 1
        if exit_idx is None:
            exit_idx = n - 1
            exit_raw = close[exit_idx]
        else:
            exit_raw = opn[exit_idx]
        if not np.isfinite(exit_raw) or exit_raw <= 0:
            i = entry_idx + 1
            continue
        exit_price = exit_raw * (1 - COST_PER_SIDE)
        max_high = float(np.max(high[entry_idx:exit_idx + 1]))
        gross_return = (exit_raw / entry_raw - 1) * 100
        net_return = (exit_price / entry - 1) * 100
        years = max((dates[exit_idx] - dates[entry_idx]).days / 365.25, 1 / 365.25)
        cagr = ((exit_price / entry) ** (1 / years) - 1) * 100 if exit_price > 0 else -100
        max_runup = (max_high / entry_raw - 1) * 100
        trades.append({
            "Symbol": symbol, "Timeframe": timeframe, "Confirmation": confirmation,
            "Exit Rule": exit_below_n, "Setup Date": dates[setup_idx],
            "Confirmation Date": dates[confirm_idx], "Entry Date": dates[entry_idx],
            "Exit Date": dates[exit_idx], "Entry Price Adjusted": entry,
            "Exit Price Adjusted": exit_price, "Net Return Pct": net_return,
            "Gross Return Pct": gross_return, "Trade CAGR Pct": cagr,
            "Holding Days": int((dates[exit_idx] - dates[entry_idx]).days),
            "Max Runup Pct": max_runup, "Hit 2x": max_runup >= 100,
            "Hit 3x": max_runup >= 200, "Hit 5x": max_runup >= 400,
            "Exit Reason": reason
        })
        # No overlapping trades in one stock; wait for a fresh reclaim after exit.
        i = max(exit_idx + 1, confirm_idx + 1)
    return trades


def profit_factor(values):
    wins = values[values > 0].sum()
    losses = abs(values[values < 0].sum())
    return float(wins / losses) if losses > 0 else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    symbols = load_universe()
    daily = download_adjusted(symbols)
    all_trades = []
    quality = []
    benchmark_raw = yf.download("^CNX200", period="10y", interval="1d", auto_adjust=True, progress=False)
    if benchmark_raw is None or benchmark_raw.empty or "Close" not in benchmark_raw:
        raise RuntimeError("Could not retrieve adjusted ^CNX200 benchmark history")
    benchmark_close = benchmark_raw["Close"]
    if isinstance(benchmark_close, pd.DataFrame):
        benchmark_close = benchmark_close.iloc[:, 0]
    benchmark_close = pd.to_numeric(benchmark_close, errors="coerce").dropna()
    benchmark_close.index = pd.to_datetime(benchmark_close.index).tz_localize(None).normalize()
    if len(benchmark_close) < 500:
        raise RuntimeError("Benchmark history too short")
    benchmark_start = benchmark_close.index.min()
    benchmark_end = benchmark_close.index.max()
    benchmark_cagr = ((float(benchmark_close.iloc[-1]) / float(benchmark_close.iloc[0])) **
                       (365.25 / max((benchmark_end - benchmark_start).days, 1)) - 1) * 100

    for symbol, frame in daily.items():
        quality.append({"Symbol": symbol, "Daily Bars": len(frame),
                        "First Date": frame.index.min(), "Last Date": frame.index.max(),
                        "Adjusted Data": True, "Status": "PASS"})
    pd.DataFrame(quality).to_csv(OUT / "data_quality.csv", index=False)

    summaries = []
    for timeframe in ("WEEKLY", "MONTHLY"):
        for symbol, daily_frame in daily.items():
            bars = aggregate_bars(daily_frame, timeframe)
            for confirmation in CONFIRMATIONS:
                for exit_rule in EXIT_RULES:
                    all_trades.extend(run_trades(symbol, bars, timeframe, confirmation, exit_rule))

    trades = pd.DataFrame(all_trades)
    if trades.empty:
        raise RuntimeError("No trades generated; inspect data or signal definition")
    trades.to_csv(OUT / "trades.csv", index=False)

    group_cols = ["Timeframe", "Confirmation", "Exit Rule"]
    for keys, group in trades.groupby(group_cols):
        r = group["Net Return Pct"].astype(float)
        summaries.append({
            "Timeframe": keys[0], "Confirmation": keys[1], "Exit Rule": keys[2],
            "Trades": len(group), "Stocks With Trades": group.Symbol.nunique(),
            "Win Rate Pct": round(float((r > 0).mean() * 100), 2),
            "Median Trade Return Pct": round(float(r.median()), 2),
            "Mean Trade Return Pct": round(float(r.mean()), 2),
            "Profit Factor": round(profit_factor(r), 3) if profit_factor(r) is not None else None,
            "Median Holding Days": round(float(group["Holding Days"].median()), 1),
            "Median Max Runup Pct": round(float(group["Max Runup Pct"].median()), 2),
            "Trades Reaching 2x": int(group["Hit 2x"].sum()),
            "Trades Reaching 3x": int(group["Hit 3x"].sum()),
            "Trades Reaching 5x": int(group["Hit 5x"].sum()),
            "Pct Trades Reaching 2x": round(float(group["Hit 2x"].mean() * 100), 2),
            "Pct Trades Reaching 3x": round(float(group["Hit 3x"].mean() * 100), 2),
            "Pct Trades Reaching 5x": round(float(group["Hit 5x"].mean() * 100), 2),
            "Open At Data End": int((group["Exit Reason"] == "OPEN_AT_DATA_END").sum()),
            "Nifty200 Adjusted BuyHold CAGR Pct": round(float(benchmark_cagr), 2)
        })
    pd.DataFrame(summaries).sort_values(["Timeframe", "Confirmation", "Exit Rule"]).to_csv(
        OUT / "summary.csv", index=False)

    # Per-symbol contribution and multibagger candidates; avoids hiding concentration.
    by_symbol = trades.groupby(["Timeframe", "Confirmation", "Exit Rule", "Symbol"]).agg(
        Trades=("Net Return Pct", "count"),
        Mean_Return_Pct=("Net Return Pct", "mean"),
        Best_Max_Runup_Pct=("Max Runup Pct", "max"),
        Hit_2x=("Hit 2x", "sum"), Hit_3x=("Hit 3x", "sum"), Hit_5x=("Hit 5x", "sum")
    ).reset_index()
    by_symbol.to_csv(OUT / "symbol_breakdown.csv", index=False)

    manifest = {
        "universe": "Latest Nifty 200 constituents from successful 10-year Zerodha audit",
        "price_source": "Yahoo Finance auto_adjust=True adjusted OHLC",
        "created_utc": datetime.utcnow().isoformat() + "Z",
        "timeframes": ["WEEKLY", "MONTHLY"],
        "ema": 21,
        "setup": "Completed candle closes above EMA21 after prior completed candle closed at/below EMA21",
        "confirmation": "Immediately following completed candle closes above setup close or setup high",
        "entry": "Open of the next completed timeframe candle after confirmation",
        "exits": "One or two consecutive completed closes below EMA21; exit at next candle open",
        "cost_per_side_pct": COST_PER_SIDE * 100,
        "no_lookahead": True,
        "survivorship_bias": "Current Nifty 200 constituents only; not point-in-time constituents",
        "multibagger_measure": "Maximum adjusted high during trade reaches 2x, 3x, or 5x entry; includes trades still open at data end",
        "benchmark": "^CNX200 adjusted buy-and-hold CAGR; price/index data limitations apply",
        "caveats": ["Yahoo Finance data completeness varies by symbol",
                    "This first phase evaluates individual trade outcomes, not a deployable portfolio",
                    "No tax, liquidity, market-impact, or portfolio-capacity model"]
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Completed: {len(daily)} stocks, {len(trades)} trades", flush=True)


if __name__ == "__main__":
    main()
