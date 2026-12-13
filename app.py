import streamlit as st

from ui_theme import apply_dashboard_theme

st.set_page_config(page_title="Trading Dashboard", page_icon="📊", layout="wide")
apply_dashboard_theme()

st.title("📊 Trading Dashboard")
st.caption("Choose a scanner and run it independently.")

st.info(
    "Each scanner runs separately and displays its own latest results. "
    "No combined scan is run from this page. No automatic orders are placed."
)

left, middle, right = st.columns(3)

with left:
    with st.container(border=True):
        st.markdown("### 📈 Trade Radar")
        st.write("Swing and positional setups based on trend, EMA20 and price action.")
        st.page_link("pages/1_Trade_Radar.py", label="Open Trade Radar", icon="↗", use_container_width=True)

with middle:
    with st.container(border=True):
        st.markdown("### 🧱 Flat Base")
        st.write("Swing and positional flat-base consolidation and breakout setups.")
        st.page_link("pages/2_Flat_Base.py", label="Open Flat Base", icon="↗", use_container_width=True)

with right:
    with st.container(border=True):
        st.markdown("### 🚀 Momentum Monitor")
        st.write("Relative strength, momentum leaders and weakening trends.")
        st.page_link("pages/3_Momentum_Monitor.py", label="Open Momentum Monitor", icon="↗", use_container_width=True)
