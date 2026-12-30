import pandas as pd
import streamlit as st
from ui_theme import apply_dashboard_theme
from scan_state import hydrate_scan_results

st.set_page_config(page_title="Short-Term Scanner", page_icon="📈", layout="wide")
apply_dashboard_theme()
hydrate_scan_results()
st.sidebar.page_link("app.py", label="Daily Overview", icon="🏠")
st.sidebar.page_link("pages/1_Swing_Positional_Scanner.py", label="Short-Term", icon="📈")
st.sidebar.page_link("pages/3_Momentum_Monitor.py", label="Momentum", icon="🚀")
st.sidebar.page_link("pages/4_Long_Term_Stock_Tracker.py", label="Long-Term", icon="📊")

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
    return {"Symbol": symbol, "Signal": "PENDING ENTRY", "Reference Close": round(float(c.iloc[-1]),2),
            "Signal ATR": round(float(atr.iloc[-1]),2), "63-session momentum %": round(float((c.iloc[-1]/c.iloc[-64]-1)*100),2),
            "Signal date": str(d["date"].iloc[-1].date())}

st.title("📈 Short-Term Swing Scanner")
st.caption("Trend Pullback · Nifty 200 · 2× signal ATR stop · No fixed target · Maximum 60-session research exit")
history = st.session_state.get("swing_daily_history", {})
if not history:
    st.warning("Run Scan All from Daily Overview to load a fresh Short-Term scan.")
else:
    rows, errors = [], []
    for symbol, candles in history.items():
        try:
            row = evaluate(symbol, candles)
            if row:
                rows.append(row)
        except Exception as exc:
            errors.append({"Symbol": symbol, "Error": str(exc)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["63-session momentum %", "Symbol"], ascending=[False, True]).reset_index(drop=True)
        df.insert(0, "Rank", range(1, len(df)+1))
    st.metric("Qualifying signals", len(df))
    st.caption(f"Last Scan All: {st.session_state.get('scan_time', 'Not available')} · Ranking uses completed candles only.")
    if df.empty:
        st.info("No qualifying trend pullback on the latest completed candle.")
    else:
        st.dataframe(df, hide_index=True, use_container_width=True)
    st.caption("Pending entry is not a live BUY or a guaranteed next-open fill. The research model ranks candidates by signal-date momentum and simulates next-session open. Actual entry and stop must be based on confirmed fills; at most three concurrent positions in the tested model. This screen does not track holdings or issue orders.")
    if errors:
        with st.expander(f"Data errors ({len(errors)})"):
            st.dataframe(pd.DataFrame(errors), hide_index=True)
