
import streamlit as st

st.set_page_config(
    page_title="Trade Radar",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Trade Radar")
st.subheader("Nifty 200 Swing & Positional Scanner")

st.info("Your personal trading dashboard is being built.")

st.markdown("### Strategy Settings")

st.write("**Supertrend:** 10, 2")
st.write("**RSI:** Above 55")
st.write("**EMA:** 20 and 50")
st.write("**Stochastic RSI:** 14, 14, 3, 3")

st.markdown("### Scanner Modules")

col1, col2 = st.columns(2)

with col1:
    st.success("Weekly Trend Scanner")

with col2:
    st.success("Daily Entry Scanner")

st.markdown("### Signal Dashboard")

st.write("BUY | WATCH | EXIT | AVOID")

st.caption("Version 1.0 – Private scanner. No automatic order placement.")
