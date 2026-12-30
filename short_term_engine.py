from datetime import datetime, time
from zoneinfo import ZoneInfo
import pandas as pd

IST = ZoneInfo('Asia/Kolkata')
def evaluate(symbol, candles):
    from momentum_engine import completed_daily_data
    d = pd.DataFrame(completed_daily_data(candles))
    if d.empty:
        return None
    d.columns = d.columns.str.lower()
    d = d.dropna(subset=["date", "open", "high", "low", "close", "volume"]).reset_index(drop=True)
    if len(d) < 220:
        return None
    c, h, l = d["close"], d["high"], d["low"]
    e20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
    e50 = c.ewm(span=50, adjust=False, min_periods=50).mean()
    e200 = c.ewm(span=200, adjust=False, min_periods=200).mean()
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    signal = (c > e50) & (e50 > e200) & (e50 > e50.shift(10)) & (l <= e20) & (c > e20) & (c > c.shift())
    if not bool(signal.iloc[-1]):
        return None
    now = datetime.now(IST)
    raw = pd.DataFrame(candles)
    raw_dates = pd.to_datetime(raw["date"], errors="coerce")
    current = raw.loc[raw_dates.dt.date == now.date()]
    entry_date = None
    entry_open = None
    if not current.empty and d["date"].iloc[-1].date() < now.date():
        entry_date = now.date().isoformat()
        entry_open = float(current.iloc[0]["open"])
    return {"Symbol": symbol, "Signal date": str(d["date"].iloc[-1].date()),
            "Entry date": entry_date, "Entry reference": entry_open,
            "Reference Close": round(float(c.iloc[-1]),2),
            "Signal ATR": round(float(atr.iloc[-1]),2), "63-session momentum %": round(float((c.iloc[-1]/c.iloc[-64]-1)*100),2),
}


def display_status(row, now=None):
    """A confirmed current-session open is needed; stale snapshots cannot remain actionable."""
    now = now or datetime.now(IST)
    entry = row.get("Entry date")
    if entry:
        entry = pd.Timestamp(entry).date()
        if entry < now.date() or (entry == now.date() and now.time() >= time(15, 30)):
            return "EXPIRED"
        if entry == now.date() and time(9, 15) <= now.time() < time(15, 30):
            return "BUY CANDIDATE"
    signal = pd.Timestamp(row["Signal date"]).date()
    if signal < now.date() and now.time() >= time(15, 30):
        return "EXPIRED"
    return "WAIT"

def build_short_term_results(history):
    rows, errors = [], []
    for symbol, candles in history.items():
        try:
            row = evaluate(symbol, candles)
            if row:
                rows.append(row)
        except Exception as exc:
            errors.append({"Symbol": symbol, "Error": str(exc)})
    rows.sort(key=lambda row: (-row["63-session momentum %"], row["Symbol"]))
    return rows, errors
