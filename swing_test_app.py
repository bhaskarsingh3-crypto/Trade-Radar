
import streamlit as st
import pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo

from zerodha_data import (
    connect_zerodha,
    get_historical_data
)

from instruments import get_instrument_token

from swing_backtest import (
    prepare_backtest_data,
    detect_breakout_signals,
    run_breakout_backtest,
    breakout_performance_report
)

st.set_page_config(
    page_title="Swing Backtest Test",
    page_icon="📈",
    layout="wide"
)

st.title("Swing Trade - Backtest Lab")
st.caption("Independent testing app | Existing Trade Radar unchanged")

st.info("Maximum planned risk per trade: ₹500")

symbol = st.text_input(
    "NSE Stock Symbol",
    value="HINDALCO"
).strip().upper()

if st.button("Run Historical Backtest", type="primary"):

    with st.spinner("Connecting to Zerodha..."):
        kite, profile = connect_zerodha()

    if kite is None:
        st.error("Zerodha connection failed.")
        st.stop()

    st.success("Zerodha connected successfully.")

    with st.spinner("Finding instrument token..."):
        token = get_instrument_token(kite, symbol)

    if token is None:
        st.error("Instrument token not found.")
        st.stop()

    st.write("Instrument token:", token)

    with st.spinner("Downloading approximately 5 years of data..."):
        candles = get_historical_data(
            kite,
            token,
            interval="day",
            days=2000
        )

    if not candles:
        st.error("No historical candles received.")
        st.stop()

    df = pd.DataFrame(candles)

    # Exclude today's potentially incomplete daily candle
    today = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date()

    df = df[
        pd.to_datetime(df["date"]).dt.date < today
    ].copy()

    if df.empty:
        st.error("No completed historical candles available.")
        st.stop()

    st.success(
        f"Downloaded {len(df)} completed daily candles."
    )

    prepared = prepare_backtest_data(df)

    if prepared is None:
        st.error("Historical data preparation failed.")
        st.stop()

    signals = detect_breakout_signals(prepared)

    signal_count = int(
        signals["Breakout_Signal"].sum()
    )

    trades = run_breakout_backtest(
        df,
        target_r=1.5,
        max_risk=500
    )

    report = breakout_performance_report(trades)

    st.divider()
    st.subheader("Backtest Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric("Historical Candles", len(df))
    col2.metric("Breakout Signals", signal_count)
    col3.metric("Completed Trades", len(trades))

    st.subheader("Performance Report")

    for key, value in report.items():
        st.write(f"**{key}:** {value}")

    st.divider()
    st.subheader("Trade History")

    if not trades.empty:
        st.dataframe(
            trades,
            use_container_width=True
        )
    else:
        st.warning("No qualifying breakout trades found.")

    st.subheader("Recent Historical Prices")

    st.dataframe(
        prepared.tail(10),
        use_container_width=True
    )
