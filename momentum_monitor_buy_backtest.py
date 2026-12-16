"""Research-only backtest of the live Momentum Monitor's weekly BUY selection."""
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks

OUT = Path("momentum_monitor_buy_backtest")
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


def weekly_signal_rows(data, ranks):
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
                and r.ema20_distance <= MAX_ENTRY_EXTENSION_PCT
            ):
                candidates.append({
                    "Symbol": symbol, "Signal Date": signal_date,
                    "Rank": int(leader["Rank"]),
                    "Momentum Score": float(leader["Momentum Score"]),
                    "6M Return at Signal %": float(leader["6M Return %"]),
                    "12M Return at Signal %": float(leader["12M Return %"]),
                    "Signal Close": float(r.close),
                    "EMA20 Distance %": float(r.ema20_distance),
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


def main():
    OUT.mkdir(exist_ok=True)
    kite, _ = connect_zerodha()
    if kite is None:
        raise RuntimeError("Zerodha connection failed; check repository secrets.")
    universe = get_nifty200_stocks()
    nfo = pd.DataFrame(kite.instruments("NFO"))
    fno = set(nfo.loc[nfo.instrument_type.astype(str).str.upper().eq("FUT"), "name"].astype(str).str.upper())
    symbols = [s for s in universe if s.upper() in fno]
    data, errors = {}, []
    for i, symbol in enumerate(symbols, 1):
        try:
            token = get_instrument_token(kite, symbol)
            candles = get_historical_data(kite, token, interval="day", days=DAYS, symbol=symbol) if token else []
            d = prepare(candles)
            if d.empty:
                errors.append({"Symbol": symbol, "Error": "No token or insufficient valid history"})
            else:
                data[symbol] = d
        except Exception as exc:
            errors.append({"Symbol": symbol, "Error": str(exc)})
        print(f"Downloaded {i}/{len(symbols)}: {symbol}")
        if i < len(symbols):
            time.sleep(DELAY)
    ranks = build_monthly_ranks(data, list(data))
    signals = weekly_signal_rows(data, ranks)
    returns = measure_forward_returns(signals, data) if not signals.empty else pd.DataFrame()
    signals.to_csv(OUT / "weekly_buy_signals.csv", index=False)
    returns.to_csv(OUT / "forward_returns.csv", index=False)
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
    pd.DataFrame(errors).to_csv(OUT / "data_errors.csv", index=False)
    (OUT / "methodology.txt").write_text(
        "Research-only historical test of the live Momentum Monitor BUY rules. "
        "Uses the current Nifty 200 constituents and current F&O futures-eligible names across the entire history, so survivorship and current-constituent bias apply. "
        "Each weekly signal date is the last available trading session in that ISO week. "
        "Momentum rank is calculated cross-sectionally from the last completed calendar month available before the signal date, using 6M and 12M returns divided by annualised standard deviation of the trailing 252 daily log returns, z-scored equally and ranked. "
        "A BUY requires rank <=30, positive 6M and 12M returns, close >50DMA >150DMA >200DMA, 50DMA and 200DMA rising versus 20 sessions earlier, and close no more than 10% above EMA20. "
        "Select up to the two highest-ranked eligible stocks each week. This reproduces the current production 10% extension cap; the separately proposed PR change removing the cap is not included unless merged and deliberately retested. "
        "Entry is the next trading session open. Forward close returns, max high upside, and max low drawdown are measured over 20, 40, 60, and 120 sessions. "
        "Every weekly BUY occurrence is counted, including repeated weekly signals in the same stock; outcomes overlap and are not independent portfolio trades. "
        "No stop, exit, position sizing, portfolio concurrency, slippage beyond next-open assumption, taxes, liquidity or capacity modelling. Incomplete forward horizons are excluded. Results are descriptive and do not guarantee future performance.\n",
        encoding="utf-8"
    )
    print(f"\nSignals: {len(signals)} | Data errors: {len(errors)}")
    print("Artifacts:", OUT.resolve())


if __name__ == "__main__":
    main()
