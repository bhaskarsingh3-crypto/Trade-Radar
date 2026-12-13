import streamlit as st
import pandas as pd

from ui_theme import apply_dashboard_theme
from zerodha_data import connect_zerodha
from combined_scanner import run_all_scanners

st.set_page_config(
    page_title="Daily Overview",
    page_icon="📊",
    layout="wide"
)
apply_dashboard_theme()

st.title("📊 Daily Overview")
st.caption("One daily run for Trade Radar, Flat Base and Momentum Monitor. Research only — no automatic order placement.")

st.subheader("Run all three scanners")
st.write(
    "Downloads the Nifty 200 daily history once per stock, then reuses it across "
    "the three existing strategy engines. Momentum is calculated only for current "
    "Nifty 200 F&O underlyings."
)

if st.button("🚀 Run Scan All", type="primary", use_container_width=True):
    kite, profile = connect_zerodha()
    if kite is None:
        st.error(
            "Zerodha is not connected or the access token has expired. "
            "Open Trade Radar, complete the Zerodha login/token update, then return here."
        )
    else:
        progress = st.progress(0)
        status = st.empty()
        try:
            results = run_all_scanners(
                kite,
                progress_callback=progress.progress,
                status_callback=status.write
            )
            # Publish the completed snapshot only after all three engines finish.
            for key, value in results.items():
                st.session_state[key] = value
            st.session_state["combined_scan_complete"] = True
            status.success(
                f"All scanners completed for {results['stocks_count']} Nifty 200 stocks."
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Combined scan stopped: {exc}")
            st.warning(
                "The previous completed results, if any, have been retained. "
                "Check Zerodha connectivity and try again."
            )

trade_df = st.session_state.get("trade_radar_results")
trade_time = st.session_state.get("trade_radar_scan_time")
trade_count = st.session_state.get("trade_radar_stocks_count")
trade_errors = st.session_state.get("trade_radar_errors", pd.DataFrame())
flat_summary = st.session_state.get("flat_base_scan_summary", {})
flat_time = flat_summary.get("scan_time") if isinstance(flat_summary, dict) else None
flat_count = flat_summary.get("scanned") if isinstance(flat_summary, dict) else None
flat_swing = st.session_state.get("flat_base_swing", pd.DataFrame())
flat_positional = st.session_state.get("flat_base_positional", pd.DataFrame())
momentum_df = st.session_state.get("momentum_results")
momentum_time = st.session_state.get("momentum_scan_time")
momentum_errors = st.session_state.get("momentum_errors", pd.DataFrame())

st.divider()
st.subheader("Latest scan snapshot")

def safe_len(value):
    return len(value) if isinstance(value, (pd.DataFrame, list, tuple)) else 0

def show_status(title, timestamp, scanned, metrics, page):
    with st.container(border=True):
        st.subheader(title)
        if timestamp:
            st.caption(f"Last scan: {timestamp}")
            st.metric("Stocks scanned", scanned if scanned is not None else "—")
            st.write(metrics)
        else:
            st.info("No scan results in this session yet.")
        st.page_link(page, label=f"Open {title}", icon="↗")

if isinstance(trade_df, pd.DataFrame):
    buy_count = int((trade_df.get("Signal", pd.Series(dtype=str)) == "BUY").sum())
    watch_count = int((trade_df.get("Signal", pd.Series(dtype=str)) == "STRONG WATCH").sum())
    error_count = int((trade_df.get("Signal", pd.Series(dtype=str)) == "ERROR").sum())
    trade_metrics = f"{buy_count} BUY · {watch_count} STRONG WATCH · {error_count} errors"
else:
    trade_metrics = "No Trade Radar results available."

flat_metrics = (
    f"Swing: {safe_len(flat_swing)} opportunities · "
    f"Positional: {safe_len(flat_positional)} opportunities · "
    f"{flat_summary.get('errors', 0)} errors"
    if isinstance(flat_summary, dict) and flat_summary else
    "No Flat Base results available."
)

if isinstance(momentum_df, pd.DataFrame):
    status_counts = momentum_df.get("Status", pd.Series(dtype=str)).value_counts()
    momentum_metrics = (
        f"{int(status_counts.get('READY TO BUY', 0))} READY · "
        f"{int(status_counts.get('NEAR BUY', 0))} NEAR BUY · "
        f"{int(status_counts.get('STRONGEST MOMENTUM', 0))} LEADERS · "
        f"{int(status_counts.get('TREND WEAKENING', 0))} WEAKENING"
    )
else:
    momentum_metrics = "No Momentum Monitor results available."

c1, c2, c3 = st.columns(3)
with c1:
    show_status("Trade Radar", trade_time, trade_count, trade_metrics, "pages/1_Trade_Radar.py")
with c2:
    show_status("Flat Base", flat_time, flat_count, flat_metrics, "pages/2_Flat_Base.py")
with c3:
    show_status("Momentum Monitor", momentum_time, len(momentum_df) if isinstance(momentum_df, pd.DataFrame) else None, momentum_metrics, "pages/3_Momentum_Monitor.py")

if st.session_state.get("combined_scan_complete"):
    st.success("Latest combined scan completed. Each strategy's own rules and category logic remain separate.")

st.caption(
    "The combined scan reuses one 1900-calendar-day download per Nifty 200 stock. "
    "Trade Radar receives only its original 400-calendar-day window; Flat Base and "
    "Momentum receive their original 1900-day window. Current F&O eligibility is "
    "checked from Zerodha's NFO instrument master."
)
st.caption(
    "Results are held in this Streamlit session. A server restart or new session can clear them. "
    "No orders are placed automatically."
)
