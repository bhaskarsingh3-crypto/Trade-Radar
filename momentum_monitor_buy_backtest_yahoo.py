"""Research-only backtest of the live Momentum Monitor's weekly BUY selection."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import yfinance as yf
from universe import get_nifty200_stocks

OUT = Path("momentum_monitor_buy_backtest_yahoo")
DAYS = 1900
DELAY = 0.40
TOP_LEADERS = 30
MAX_BUYS = 2
MAX_ENTRY_EXTENSION_PCT = 10.0
HORIZONS = {"20D": 20, "40D": 40, "60D": 60, "120D": 120}
IST = ZoneInfo("Asia/Kolkata")


def prepare(candles):
    d = pd.DataFrame(candles)
    if d.empty or "date" not in d:
        return pd.DataFrame()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    if d["date"].dt.tz is not None:
        d["date"] = d["date"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d.dropna(subset=["date"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        if col not in d:
            d[col] = np.nan
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["open", "high", "low", "close"])
    d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)].reset_index(drop=True)
    if len(d) < 253:
        return pd.DataFrame()
    c = d.close.astype(float)
    d["ema20"] = c.ewm(span=20, adjust=False, min_periods=20).mean()
    d["ma50"] = c.rolling(50).mean()
    d["ma150"] = c.rolling(150).mean()
    d["ma200"] = c.rolling(200).mean()
    d["ma50_20ago"] = c.shift(20).rolling(50).mean()
    d["ma200_20ago"] = c.shift(20).rolling(200).mean()
    d["trend"] = (
        (c > d.ma50) & (d.ma50 > d.ma150) & (d.ma150 > d.ma200)
        & (d.ma50 > d.ma50_20ago) & (d.ma200 > d.ma200_20ago)
    )
    d["ema20_distance"] = (c / d.ema20 - 1.0) * 100
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi14"] = 100 - (100 / (1 + rs))
    d.loc[(loss == 0) & (gain > 0), "rsi14"] = 100.0
    return d


def build_monthly_ranks(data, universe):
    rows = []
    for symbol in universe:
        d = data.get(symbol)
        if d is None or d.empty:
            continue
        monthly = d.groupby(d.date.dt.to_period("M")).close.last()
        for period in monthly.index:
            if period - 6 not in monthly.index or period - 12 not in monthly.index:
                continue
            anchor_rows = d[d.date.dt.to_period("M") == period]
            if anchor_rows.empty:
                continue
            anchor_date = anchor_rows.date.max()
            closes = d.loc[d.date <= anchor_date, "close"].astype(float)
            log_returns = np.log(closes / closes.shift(1)).dropna().tail(252)
            if len(log_returns) < 252:
                continue
            vol = float(log_returns.std(ddof=1) * np.sqrt(252))
            p0, p6, p12 = float(monthly.loc[period]), float(monthly.loc[period-6]), float(monthly.loc[period-12])
            if not np.isfinite(vol) or vol <= 0 or min(p0, p6, p12) <= 0:
                continue
            r6, r12 = p0 / p6 - 1, p0 / p12 - 1
            rows.append({
                "Symbol": symbol, "Period": period,
                "6M Return %": r6 * 100, "12M Return %": r12 * 100,
                "Risk Adj 6M": r6 / vol, "Risk Adj 12M": r12 / vol,
            })
    raw = pd.DataFrame(rows)
    ranks = {}
    if raw.empty:
        return ranks
    for period, g in raw.groupby("Period"):
        g = g.copy()
        for src, dst in (("Risk Adj 6M", "Z6"), ("Risk Adj 12M", "Z12")):
            sd = g[src].std(ddof=0)
            g[dst] = 0.0 if not np.isfinite(sd) or sd == 0 else (g[src] - g[src].mean()) / sd
        z = .5 * g.Z6 + .5 * g.Z12
        g["Momentum Score"] = np.where(z >= 0, 1 + z, 1 / (1 - z))
        g = g.sort_values(["Momentum Score", "12M Return %"], ascending=False).reset_index(drop=True)
        g["Rank"] = np.arange(1, len(g) + 1)
        ranks[period] = g.set_index("Symbol").to_dict("index")
    return ranks


def weekly_signal_rows(data, ranks, max_extension_pct=MAX_ENTRY_EXTENSION_PCT):
    # Use the final available trading session of each ISO week.
    all_dates = sorted(set(pd.Timestamp(x) for d in data.values() for x in d.date))
    by_week = {}
    for day in all_dates:
        by_week[day.isocalendar()[:2]] = day
    signals = []
    for week, signal_date in sorted(by_week.items(), key=lambda x: x[1]):
        anchor = signal_date.to_period("M") - 1
        cohort = ranks.get(anchor, {})
        candidates = []
        for symbol, d in data.items():
            if symbol not in cohort:
                continue
            hit = d[d.date == signal_date]
            if hit.empty:
                continue
            r = hit.iloc[-1]
            leader = cohort[symbol]
            if (
                leader["Rank"] <= TOP_LEADERS
                and leader["6M Return %"] > 0
                and leader["12M Return %"] > 0
                and bool(r.trend)
                and np.isfinite(r.ema20_distance)
                and (max_extension_pct is None or r.ema20_distance <= max_extension_pct)
            ):
                candidates.append({
                    "Symbol": symbol, "Signal Date": signal_date,
                    "Rank": int(leader["Rank"]),
                    "Momentum Score": float(leader["Momentum Score"]),
                    "6M Return at Signal %": float(leader["6M Return %"]),
                    "12M Return at Signal %": float(leader["12M Return %"]),
                    "Signal Close": float(r.close),
                    "EMA20 Distance %": float(r.ema20_distance),
                    "RSI14": float(r.rsi14) if np.isfinite(r.rsi14) else np.nan,
                })
        candidates.sort(key=lambda x: (x["Rank"], -x["Momentum Score"]))
        signals.extend(candidates[:MAX_BUYS])
    return pd.DataFrame(signals)


def measure_forward_returns(signals, data):
    rows = []
    for signal in signals.to_dict("records"):
        d = data[signal["Symbol"]]
        next_rows = d[d.date > signal["Signal Date"]]
        if next_rows.empty:
            continue
        entry_row = next_rows.iloc[0]
        entry_date, entry = entry_row.date, float(entry_row.open)
        if not np.isfinite(entry) or entry <= 0:
            continue
        for label, n in HORIZONS.items():
            future = d[d.date >= entry_date].head(n)
            if len(future) < n:
                continue
            last = future.iloc[-1]
            rows.append({
                **signal, "Entry Date": entry_date, "Entry Price": entry,
                "Horizon": label,
                "Return %": (float(last.close) / entry - 1) * 100,
                "Max Upside %": (float(future.high.max()) / entry - 1) * 100,
                "Max Drawdown %": (float(future.low.min()) / entry - 1) * 100,
                "Sessions": len(future),
            })
    return pd.DataFrame(rows)


def summarize(returns, group_cols):
    if returns.empty:
        return pd.DataFrame()
    rows = []
    for keys, g in returns.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        r = g["Return %"]
        row = dict(zip(group_cols, keys))
        row.update({
            "Signals": len(g),
            "Average Return %": round(r.mean(), 2),
            "Median Return %": round(r.median(), 2),
            "Positive %": round((r > 0).mean() * 100, 1),
            "Return >=20% %": round((r >= 20).mean() * 100, 1),
            "Return >=30% %": round((r >= 30).mean() * 100, 1),
            "Average Max Upside %": round(g["Max Upside %"].mean(), 2),
            "Average Max Drawdown %": round(g["Max Drawdown %"].mean(), 2),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def download_yahoo_history(symbols):
    """Download daily NSE history from Yahoo Finance in manageable batches."""
    data, errors = {}, []
    batch_size = 20
    for start in range(0, len(symbols), batch_size):
        batch = symbols[start:start + batch_size]
        tickers = [f"{symbol}.NS" for symbol in batch]
        try:
            raw = yf.download(
                tickers=tickers,
                period="5y",
                interval="1d",
                group_by="ticker",
                auto_adjust=False,
                actions=False,
                threads=True,
                progress=False,
            )
        except Exception as exc:
            for symbol in batch:
                errors.append({"Symbol": symbol, "Error": f"Yahoo batch download failed: {exc}"})
            continue

        for symbol, ticker in zip(batch, tickers):
            try:
                if raw.empty:
                    raise ValueError("Yahoo returned an empty batch")
                if isinstance(raw.columns, pd.MultiIndex):
                    if ticker in raw.columns.get_level_values(0):
                        frame = raw[ticker].copy()
                    elif ticker in raw.columns.get_level_values(-1):
                        frame = raw.xs(ticker, axis=1, level=-1).copy()
                    else:
                        raise ValueError("Ticker missing from Yahoo response")
                else:
                    if len(batch) != 1:
                        raise ValueError("Unexpected single-ticker response for multi-ticker batch")
                    frame = raw.copy()

                frame = frame.reset_index()
                rename = {}
                for col in frame.columns:
                    key = str(col).strip().lower()
                    if key in ("date", "datetime"):
                        rename[col] = "date"
                    elif key in ("open", "high", "low", "close", "volume"):
                        rename[col] = key
                frame = frame.rename(columns=rename)
                d = prepare(frame)
                if d.empty:
                    raise ValueError("No valid daily history or fewer than 253 sessions")
                data[symbol] = d
            except Exception as exc:
                errors.append({"Symbol": symbol, "Error": str(exc)})
        print(f"Yahoo batches processed: {min(start + batch_size, len(symbols))}/{len(symbols)}")
    return data, errors


def main():
    OUT.mkdir(exist_ok=True)
    universe = get_nifty200_stocks()
    print(f"Current Nifty 200 universe: {len(universe)} symbols")
    data, errors = download_yahoo_history(universe)

    if not data:
        raise RuntimeError("Yahoo Finance returned no usable stock histories.")

    ranks = build_monthly_ranks(data, list(data))
    signals = weekly_signal_rows(data, ranks, MAX_ENTRY_EXTENSION_PCT)
    signals_no_cap = weekly_signal_rows(data, ranks, None)
    returns = measure_forward_returns(signals, data) if not signals.empty else pd.DataFrame()
    returns_no_cap = measure_forward_returns(signals_no_cap, data) if not signals_no_cap.empty else pd.DataFrame()

    signals.to_csv(OUT / "weekly_buy_signals.csv", index=False)
    returns.to_csv(OUT / "forward_returns.csv", index=False)

    if not returns.empty or not returns_no_cap.empty:
        variant_frames = []
        if not returns.empty:
            capped = returns.copy()
            capped["Variant"] = "Current 10% EMA20 cap"
            variant_frames.append(capped)
        if not returns_no_cap.empty:
            uncapped = returns_no_cap.copy()
            uncapped["Variant"] = "No EMA20 extension cap"
            variant_frames.append(uncapped)
        variants = pd.concat(variant_frames, ignore_index=True)
        cap_summary = summarize(variants, ["Variant", "Horizon"])
        cap_summary.to_csv(OUT / "ema20_cap_comparison.csv", index=False)
        print("\nEMA20 CAP COMPARISON\n", cap_summary.to_string(index=False))

    if not returns.empty:
        rsi = returns.copy()
        rsi["RSI Group"] = pd.cut(
            rsi["RSI14"], bins=[-np.inf, 60, 70, np.inf],
            labels=["RSI <=60", "RSI 60-70", "RSI >70"], right=True
        )
        rsi_summary = summarize(rsi.dropna(subset=["RSI Group"]), ["RSI Group", "Horizon"])
        rsi_summary.to_csv(OUT / "rsi_group_comparison.csv", index=False)
        print("\nRSI GROUP COMPARISON\n", rsi_summary.to_string(index=False))

    if not returns.empty:
        summary = summarize(returns, ["Horizon"])
        by_year = returns.copy()
        by_year["Signal Year"] = pd.to_datetime(by_year["Signal Date"]).dt.year
        yearly = summarize(by_year, ["Horizon", "Signal Year"])
        by_symbol = summarize(returns, ["Symbol", "Horizon"])
        summary.to_csv(OUT / "summary.csv", index=False)
        yearly.to_csv(OUT / "yearly_summary.csv", index=False)
        by_symbol.to_csv(OUT / "symbol_summary.csv", index=False)
        print("\nFORWARD RETURN SUMMARY\n", summary.to_string(index=False))
        print("\nYEARLY SUMMARY\n", yearly.to_string(index=False))
    else:
        print("No eligible BUY signals or complete forward outcomes were produced.")

    pd.DataFrame(errors).to_csv(OUT / "data_errors.csv", index=False)
    (OUT / "methodology.txt").write_text(
        "Research-only historical test of Momentum Monitor weekly BUY rules using Yahoo Finance daily data. "
        "Downloads approximately five years of daily OHLCV for the current Nifty 200 constituents with .NS tickers. "
        "This is NOT an exact reproduction of the production universe: the production strategy also filters to current F&O-eligible stocks, "
        "whereas this free-data version uses all current Nifty 200 constituents. Current constituents are applied historically, causing survivorship/current-constituent bias. "
        "Yahoo Finance data is third-party data and may contain missing, adjusted, or revised observations; failed/short histories are recorded in data_errors.csv. "
        "Monthly cross-sectional momentum uses 6M and 12M returns divided by annualised standard deviation of trailing 252 daily log returns, equally z-scored and ranked. "
        "A BUY requires rank <=30, positive 6M and 12M returns, close >50DMA >150DMA >200DMA, 50DMA and 200DMA rising versus 20 sessions earlier, "
        "and close no more than 10% above EMA20 in the baseline. A parallel comparison removes only this EMA20 cap; all other rules and weekly top-two limit remain unchanged. "
        "Entry is next trading session open. Forward close returns, maximum high upside and maximum low drawdown are measured over 20, 40, 60 and 120 sessions. "
        "RSI14 is calculated with Wilder-style exponential smoothing and is descriptive only; baseline signals are grouped into RSI <=60, 60-70, and >70. "
        "Repeated weekly signals are counted independently and outcomes overlap; this is not a portfolio simulation. "
        "No stop/exit, position sizing, portfolio concurrency, slippage, taxes, liquidity or capacity modelling. "
        "The 10% EMA20 cap is retained to reproduce the current production rule. "
        "This version is for preliminary research and must be compared with broker-grade data before changing live rules.\n",
        encoding="utf-8",
    )
    print(f"\nUsable symbols: {len(data)} | Capped signals: {len(signals)} | No-cap signals: {len(signals_no_cap)} | Data errors: {len(errors)}")
    print("Artifacts:", OUT.resolve())


if __name__ == "__main__":
    main()
