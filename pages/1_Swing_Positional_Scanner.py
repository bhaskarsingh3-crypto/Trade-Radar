import pandas as pd
import streamlit as st
from ui_theme import apply_dashboard_theme
from scan_state import hydrate_scan_results
from short_term_engine import build_short_term_results, display_status

st.set_page_config(page_title="Short-Term Scanner", page_icon="📈", layout="wide")
apply_dashboard_theme()
hydrate_scan_results()
st.sidebar.page_link("app.py", label="Daily Overview", icon="🏠")
st.sidebar.page_link("pages/1_Swing_Positional_Scanner.py", label="Short-Term", icon="📈")
st.sidebar.page_link("pages/3_Momentum_Monitor.py", label="Momentum", icon="🚀")
st.sidebar.page_link("pages/4_Long_Term_Stock_Tracker.py", label="Long-Term", icon="📊")

st.title("📈 Short-Term Swing Scanner")
st.caption("Trend Pullback · Nifty 200 · 2× signal ATR research stop · Maximum 60-session research exit")
rows = st.session_state.get("short_term_signals")
errors = st.session_state.get("short_term_errors", [])
if rows is None and st.session_state.get("swing_daily_history"):
    rows, errors = build_short_term_results(st.session_state["swing_daily_history"])
if rows is None:
    st.warning("Run Scan All from Daily Overview to load Short-Term results.")
else:
    df = pd.DataFrame(rows)
    st.caption(f"Last Scan All: {st.session_state.get('scan_time', 'Not available')} · Reopening does not refresh prices or signals.")
    if df.empty:
        st.info("No qualifying trend pullback on the latest completed candle.")
    else:
        df["Status"] = [display_status(row) for row in rows]
        df.insert(0, "Rank", range(1, len(df)+1))
        counts = df["Status"].value_counts()
        a,b,c = st.columns(3)
        a.metric("BUY candidates", int(counts.get("BUY CANDIDATE", 0)))
        b.metric("WAIT", int(counts.get("WAIT", 0)))
        c.metric("EXPIRED", int(counts.get("EXPIRED", 0)))
        active = df[df["Status"] != "EXPIRED"]
        if not active.empty:
            st.subheader("Active candidates — maximum 3 research slots")
            st.dataframe(active.head(3), hide_index=True, use_container_width=True)
        else:
            st.info("No currently actionable entry. Run Scan All during the next open session to check fresh entries.")
        with st.expander("All detected setups, including expired"):
            st.dataframe(df, hide_index=True, use_container_width=True)
    st.caption("BUY CANDIDATE means the next-session opening candle was available when scanned and the entry window remains open. Entry reference is that session's open, not a guaranteed fill or a live price. WAIT means no confirmed entry window. EXPIRED means the saved window is no longer actionable. No orders are placed.")
    if errors:
        with st.expander(f"Data errors ({len(errors)})"):
            st.dataframe(pd.DataFrame(errors), hide_index=True)
