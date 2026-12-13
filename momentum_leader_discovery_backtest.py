"""Research-only Nifty 500 long-term leader discovery test.

Compares monthly 21 EMA states with earlier daily trend-reclaim states.
No live scanner or order logic is changed.
"""
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests
from io import StringIO

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token

OUT = Path("momentum_leader_discovery_results")
DAYS, DELAY = 2500, 0.40
CUSTOM_SYMBOLS = {
    "PVRINOX", "LEELA", "LAURUSLABS", "DIVISLAB", "SBIN",
    "BANKBARODA", "CANBK", "PNB", "UNIONBANK", "ICICIBANK",
    "HDFCBANK", "AXISBANK", "FEDERALBNK", "INDUSINDBK"
}
HORIZONS = {"3M": 63, "6M": 126, "12M": 252, "24M": 504, "36M": 756}


def load_nifty500():
    urls = [
        "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
        "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
        "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
    ]
    errors = []
    for url in urls:
        try:
            r = requests.get(url, headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://www.niftyindices.com/"
            }, timeout=25)
            r.raise_for_status()
            df = pd.read_csv(StringIO(r.text))
            col = next(c for c in df.columns if str(c).strip().lower() == "symbol")
            symbols = {str(x).strip().upper() for x in df[col].dropna() if str(x).strip()}
            if len(symbols) < 450:
                raise ValueError(f"Only {len(symbols)} symbols returned")
            return sorted(symbols | CUSTOM_SYMBOLS), len(symbols), url
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError("Unable to load Nifty 500 constituents: " + " | ".join(errors))


def prepare(candles):
    d = pd.DataFrame(candles)
    if d.empty or "date" not in d:
        return pd.DataFrame()
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    if d["date"].dt.tz is not None:
        d["date"] = d["date"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d.dropna(subset=["date"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    if now.strftime("%H:%M") < "15:45":
        d = d[d["date"].dt.normalize() < pd.Timestamp(now.date())].reset_index(drop=True)
    for c in ("open", "high", "low", "close", "volume"):
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["open", "high", "low", "close"])
    d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)].reset_index(drop=True)
    if len(d) < 260:
        return pd.DataFrame()
    c = d.close.astype(float)
    d["sma20"] = c.rolling(20).mean()
    d["sma50"] = c.rolling(50).mean()
    d["sma200"] = c.rolling(200).mean()
    d["sma50_rising"] = d.sma50 > d.sma50.shift(20)
    d["daily_reclaim"] = (c > d.sma20) & (c > d.sma50) & d.sma50_rising
    return d


def monthly_frame(d):
    x = d.copy()
    x["month"] = x.date.dt.to_period("M")
    m = x.groupby("month").agg(
        date=("date", "last"), close=("close", "last")
    ).reset_index()
    m["ema21"] = m.close.ewm(span=21, adjust=False).mean()
    m["ema21_rising"] = m.ema21 > m.ema21.shift(3)
    m["above_21ema"] = m.close > m.ema21
    m["return_6m"] = m.close / m.close.shift(6) - 1
    m["return_12m"] = m.close / m.close.shift(12) - 1
    m["m21_above"] = m.above_21ema
    m["m21_rising"] = m.above_21ema & m.ema21_rising
    return m


def main():
    OUT.mkdir(exist_ok=True)
    kite, _ = connect_zerodha()
    if kite is None:
        raise RuntimeError("Zerodha connection failed; check Actions secrets.")
    symbols, index_count, source = load_nifty500()
    data, errors = {}, []
    for n, sym in enumerate(symbols, 1):
        try:
            token = get_instrument_token(kite, sym)
            raw = get_historical_data(kite, token, interval="day", days=DAYS, symbol=sym) if token else []
            d = prepare(raw)
            if d.empty:
                errors.append({"Symbol": sym, "Error": "No token or insufficient daily history"})
            else:
                data[sym] = d
        except Exception as exc:
            errors.append({"Symbol": sym, "Error": str(exc)})
        print(f"Downloaded {n}/{len(symbols)}: {sym}")
        if n < len(symbols):
            time.sleep(DELAY)

    monthly = {s: monthly_frame(d) for s, d in data.items()}
    # Cross-sectional six-month return percentile at each completed month.
    rs_rows = []
    for sym, m in monthly.items():
        for r in m.itertuples():
            if pd.notna(r.return_6m):
                rs_rows.append({"Symbol": sym, "Month": r.month, "RS 6M": r.return_6m})
    rs = pd.DataFrame(rs_rows)
    if not rs.empty:
        rs["RS Percentile"] = rs.groupby("Month")["RS 6M"].rank(pct=True) * 100
    else:
        rs["RS Percentile"] = pd.Series(dtype=float)
    rs_map = {(r.Symbol, r.Month): r._asdict()["RS Percentile"] for r in rs.itertuples(index=False)}

    signals, outcomes = [], []
    for sym, d in data.items():
        m = monthly[sym]
        for k, r in m.iterrows():
            if k < 22 or k + 1 >= len(m):
                continue
            # Month-end state is known only after that month's final daily candle.
            signal_date = pd.Timestamp(r["date"])
            loc = d.index[d.date == signal_date]
            if len(loc) == 0:
                continue
            i = int(loc[-1])
            entry_i = i + 1
            if entry_i >= len(d):
                continue
            entry = float(d.iloc[entry_i].open)
            if not np.isfinite(entry) or entry <= 0:
                continue
            above = bool(r["m21_above"])
            rising = bool(r["m21_rising"])
            rs_pct = rs_map.get((sym, r["month"]), np.nan)
            # Daily reclaim is intentionally independent of the 200 DMA gate.
            daily_reclaim = bool(d.iloc[i].daily_reclaim)
            rules = {
                "MONTHLY_CLOSE_ABOVE_21EMA": above,
                "MONTHLY_ABOVE_21EMA_RISING": rising,
                "MONTHLY_21EMA_PLUS_TOP30_RS": rising and np.isfinite(rs_pct) and rs_pct >= 70,
                "EARLY_DAILY_20_50_RECLAIM": daily_reclaim,
            }
            for rule, passed in rules.items():
                if not passed:
                    continue
                row = {
                    "Symbol": sym, "Rule": rule, "Signal Date": signal_date.date(),
                    "Entry Date": d.iloc[entry_i].date.date(), "Entry": entry,
                    "Monthly Close": float(r["close"]), "Monthly EMA21": float(r["ema21"]),
                    "EMA21 Rising": rising, "6M Return %": float(r["return_6m"] * 100) if pd.notna(r["return_6m"]) else np.nan,
                    "12M Return %": float(r["return_12m"] * 100) if pd.notna(r["return_12m"]) else np.nan,
                    "RS Percentile": rs_pct,
                }
                signals.append(row)
                for label, bars in HORIZONS.items():
                    end = entry_i + bars - 1
                    if end >= len(d):
                        continue
                    future = d.iloc[entry_i:end+1]
                    outcomes.append({
                        **row, "Horizon": label,
                        "Forward Return %": (float(d.iloc[end].close) / entry - 1) * 100,
                        "Max Upside %": (float(future.high.max()) / entry - 1) * 100,
                        "Max Drawdown %": (float(future.low.min()) / entry - 1) * 100,
                        "Winner 50%": bool(float(d.iloc[end].close) / entry - 1 >= .5),
                        "Winner 100%": bool(float(d.iloc[end].close) / entry - 1 >= 1.0),
                    })

    sdf, odf = pd.DataFrame(signals), pd.DataFrame(outcomes)
    sdf.to_csv(OUT / "monthly_21ema_signals.csv", index=False)
    odf.to_csv(OUT / "monthly_21ema_outcomes.csv", index=False)
    pd.DataFrame(errors).to_csv(OUT / "data_errors.csv", index=False)
    pd.DataFrame([{
        "Nifty500 constituents loaded": index_count,
        "Custom symbols added": len(CUSTOM_SYMBOLS),
        "Total symbols requested": len(symbols),
        "Symbols with usable history": len(data),
        "Data errors": len(errors),
        "Universe source": source,
        "Research caveat": "Current constituents only; survivorship bias; overlapping monthly signals; no portfolio simulation."
    }]).to_csv(OUT / "run_metadata.csv", index=False)
    if not odf.empty:
        summary = odf.groupby(["Rule", "Horizon"]).agg(
            Signals=("Symbol", "size"),
            Unique_Stocks=("Symbol", "nunique"),
            Avg_Return_Pct=("Forward Return %", "mean"),
            Median_Return_Pct=("Forward Return %", "median"),
            Positive_Return_Pct=("Forward Return %", lambda x: (x > 0).mean() * 100),
            Winners_50_Pct=("Winner 50%", "mean"),
            Winners_100_Pct=("Winner 100%", "mean"),
            Avg_Max_Upside_Pct=("Max Upside %", "mean"),
            Avg_Max_Drawdown_Pct=("Max Drawdown %", "mean"),
        ).reset_index()
        for c in ("Winners_50_Pct", "Winners_100_Pct"):
            summary[c] *= 100
        summary.to_csv(OUT / "rule_summary.csv", index=False)
    print(f"Finished: {len(data)} stocks with history; {len(sdf)} rule signals; {len(odf)} forward outcomes.")


if __name__ == "__main__":
    main()
