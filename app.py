import streamlit as st
import pandas as pd

from ui_theme import apply_dashboard_theme

st.set_page_config(
    page_title="Daily Overview",
    page_icon="📊",
    layout="wide"
)
apply_dashboard_theme()

st.title("📊 Daily Overview")
st.caption("One place to review the latest results from your three independent scanners. No automatic order placement.")

def show_status(title, timestamp, scanned, detail, page):
    with st.container(border=True):
        st.subheader(title)
        if timestamp:
            st.caption(f"Last scan: {timestamp}")
            st.metric("Stocks scanned", scanned if scanned is not None else "—")
            st.write(detail)
        else:
            st.info("No scan results in this session yet. Open the scanner page to run it.")
        st.page_link(page, label=f"Open {title}", icon="↗")

# Read-only summary: each scanner continues to own its existing strategy and scan process.
trade_df = st.session_state.get("trade_radar_results")
trade_time = st.session_state.get("trade_radar_scan_time")
trade_count = st.session_state.get("trade_radar_stocks_count")
if isinstance(trade_df, pd.DataFrame):
    trade_detail = f"{len(trade_df)} result rows available."
else:
    trade_detail = "No Trade Radar result table is available yet."

flat_summary = st.session_state.get("flat_base_scan_summary", {})
flat_time = flat_summary.get("scan_time") if isinstance(flat_summary, dict) else None
flat_count = flat_summary.get("scanned") if isinstance(flat_summary, dict) else None
flat_detail = (
    f"{flat_summary.get('observations', 0)} base observations · "
    f"{flat_summary.get('errors', 0)} errors"
    if isinstance(flat_summary, dict) and flat_summary else
    "No Flat Base scan summary is available yet."
)

momentum_df = st.session_state.get("momentum_results")
momentum_time = st.session_state.get("momentum_scan_time")
momentum_count = len(momentum_df) if isinstance(momentum_df, pd.DataFrame) else None
momentum_detail = (
    f"{len(momentum_df)} ranked momentum stocks available."
    if isinstance(momentum_df, pd.DataFrame) else
    "No Momentum Monitor results are available yet."
)

st.subheader("Scanner status")
c1, c2, c3 = st.columns(3)
with c1:
    show_status("Trade Radar", trade_time, trade_count, trade_detail, "pages/1_Trade_Radar.py")
with c2:
    show_status("Flat Base", flat_time, flat_count, flat_detail, "pages/2_Flat_Base.py")
with c3:
    show_status("Momentum Monitor", momentum_time, momentum_count, momentum_detail, "pages/3_Momentum_Monitor.py")

st.divider()
st.subheader("How scanning currently works")
st.info(
    "This overview consolidates the latest results available in the current Streamlit session. "
    "The three scanners still run separately and retain their existing rules. "
    "A true single-click Scan All is not implemented yet; it requires a shared data-fetch and "
    "orchestration layer, followed by checks that each scanner produces the same signals as before."
)
st.caption("Results shown here are session-based and may reset when the app session or server restarts. Check each scanner's own page for its full output and scan controls.")
