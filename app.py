import streamlit as st
import pandas as pd

from zerodha_data import connect_zerodha
from combined_scanner import run_all_scanners
from ui_theme import apply_dashboard_theme
from scan_state import hydrate_scan_results, publish_scan_results

st.set_page_config(page_title="Daily Overview", page_icon="📊", layout="wide")

# Zerodha redirects to the app root. Route its callback to Trade Radar
# and preserve the request token so the Trade Radar page can exchange it.
if st.query_params.get("request_token"):
    st.switch_page(
        "pages/1_Trade_Radar.py",
        query_params=st.query_params.to_dict()
    )
apply_dashboard_theme()
hydrate_scan_results()

st.markdown(
    """
    <div style="padding:22px 24px;margin:4px 0 18px 0;
                border:1px solid #29415E;border-radius:18px;
                background:linear-gradient(120deg,#14263D 0%,#102033 58%,#123B43 100%);
                box-shadow:0 10px 28px rgba(0,0,0,.18);">
      <div style="font-size:12px;letter-spacing:1.8px;font-weight:750;
                  color:#66D9C8;margin-bottom:8px;">MARKET WORKSPACE · INDIA</div>
      <div style="font-size:clamp(26px,3.2vw,36px);line-height:1.15;
                  font-weight:850;color:#F3F7FC;margin-bottom:8px;">Daily Market Overview</div>
      <div style="font-size:14px;color:#B8C8DC;line-height:1.6;">
        One workspace for swing setups, flat-base breakouts, momentum leaders and long-term entries.
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:15px;">
        <span style="padding:6px 10px;border-radius:20px;background:#1B3A50;color:#8DE6D9;font-size:11px;font-weight:700;">TRADE RADAR</span>
        <span style="padding:6px 10px;border-radius:20px;background:#1B3A50;color:#8DE6D9;font-size:11px;font-weight:700;">FLAT BASE</span>
        <span style="padding:6px 10px;border-radius:20px;background:#1B3A50;color:#8DE6D9;font-size:11px;font-weight:700;">MOMENTUM</span>
        <span style="padding:6px 10px;border-radius:20px;background:#27364A;color:#D0D9E6;font-size:11px;font-weight:700;">NO AUTOMATIC ORDERS</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.subheader("One scan. Three independent strategies.")
    st.write(
        "Run one combined scan to refresh Trade Radar, Flat Base, Momentum and Long-Term Tracker using shared "
        "historical data. Each scanner keeps its own existing calculations and rules."
    )
    left, right = st.columns([2, 1])
    with left:
        st.caption("Nifty 200 coverage · F&O universe for Momentum · Weekly EMA21 long-term scan · Completed candles")
    with right:
        st.caption("Research only · No automatic orders")
    if st.button("🚀  Run Scan All", type="primary", use_container_width=True):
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
                holdings = st.session_state.get("momentum_holdings", pd.DataFrame())
                held_symbols = (
                    holdings["Symbol"].dropna().astype(str).str.strip().str.upper().tolist()
                    if isinstance(holdings, pd.DataFrame) and "Symbol" in holdings.columns
                    else []
                )
                results = run_all_scanners(
                    kite,
                    progress_callback=progress.progress,
                    status_callback=status.write,
                    held_symbols=held_symbols,
                )
                # Publish the completed snapshot only after all three engines finish.
                for key, value in results.items():
                    st.session_state[key] = value
                st.session_state["combined_scan_complete"] = True
                publish_scan_results({**results, "combined_scan_complete": True})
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
flat_summary = st.session_state.get("flat_base_scan_summary", {})
flat_time = flat_summary.get("scan_time") if isinstance(flat_summary, dict) else None
flat_count = flat_summary.get("scanned") if isinstance(flat_summary, dict) else None
flat_swing = st.session_state.get("flat_base_swing", pd.DataFrame())
flat_positional = st.session_state.get("flat_base_positional", pd.DataFrame())
momentum_df = st.session_state.get("momentum_results")
momentum_time = st.session_state.get("momentum_scan_time")

def safe_len(value):
    return len(value) if isinstance(value, (pd.DataFrame, list, tuple)) else 0

trade_buy = int((trade_df.get("Signal", pd.Series(dtype=str)) == "BUY").sum()) if isinstance(trade_df, pd.DataFrame) else 0
trade_watch = int((trade_df.get("Signal", pd.Series(dtype=str)) == "STRONG WATCH").sum()) if isinstance(trade_df, pd.DataFrame) else 0
trade_errors = int((trade_df.get("Signal", pd.Series(dtype=str)) == "ERROR").sum()) if isinstance(trade_df, pd.DataFrame) else 0
flat_total = safe_len(flat_swing) + safe_len(flat_positional)
flat_errors = flat_summary.get("errors", 0) if isinstance(flat_summary, dict) else 0
momentum_counts = momentum_df.get("Status", pd.Series(dtype=str)).value_counts() if isinstance(momentum_df, pd.DataFrame) else pd.Series(dtype=int)
# Canonical Momentum Monitor statuses are BUY / RISING LEADER.
momentum_ready = int(momentum_counts.get("BUY", 0))
momentum_near = 0
momentum_leaders = int(momentum_counts.get("RISING LEADER", 0))
momentum_weak = 0
live_price_error = st.session_state.get("live_price_error")

st.divider()
st.subheader("Latest scan snapshot")
st.caption("Results shown here are from the latest completed scan in this session. A dash means no result is currently loaded.")

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Trade Radar BUY", trade_buy if isinstance(trade_df, pd.DataFrame) else "—")
with c2:
    st.metric("Trade Radar Strong Watch", trade_watch if isinstance(trade_df, pd.DataFrame) else "—")
with c3:
    st.metric("Flat Base opportunities", flat_total if isinstance(flat_summary, dict) and flat_summary else "—")
with c4:
    st.metric("Momentum leaders", momentum_leaders if isinstance(momentum_df, pd.DataFrame) else "—")

with st.container(border=True):
    st.markdown("### Scan health & freshness")
    st.caption("Session-level status from the latest results already loaded. This panel does not imply live exchange connectivity.")
    status_cols = st.columns(3)
    with status_cols[0]:
        st.markdown("**TRADE RADAR**")
        st.write("Loaded" if isinstance(trade_df, pd.DataFrame) and trade_time else "Not scanned in this session")
        st.caption(f"Last scan: {trade_time or '—'}")
    with status_cols[1]:
        st.markdown("**FLAT BASE**")
        st.write("Loaded" if isinstance(flat_summary, dict) and flat_summary else "Not scanned in this session")
        st.caption(f"Last scan: {flat_time or '—'}")
    with status_cols[2]:
        st.markdown("**MOMENTUM**")
        st.write("Loaded" if isinstance(momentum_df, pd.DataFrame) and momentum_time else "Not scanned in this session")
        st.caption(f"Last scan: {momentum_time or '—'}")

if live_price_error:
    st.warning(
        "Live CMP could not be refreshed. Technical scanner results are still available; "
        f"check the quote connection before relying on displayed market prices. Details: {live_price_error}"
    )

st.info(
    "Market index quotes and advance/decline breadth are not currently supplied to this overview. "
    "They are intentionally not displayed as live indicators until a verified data source is connected."
)

st.subheader("Strategy workspaces")
st.caption("Each scanner retains its own independent strategy and signal rules.")
a, b, c = st.columns(3)

with a:
    with st.container(border=True):
        st.markdown("### 📈 Trade Radar")
        st.caption("Swing & positional trend setups")
        if isinstance(trade_df, pd.DataFrame) and trade_time:
            st.metric("Stocks scanned", trade_count if trade_count is not None else "—")
            x, y = st.columns(2)
            x.metric("BUY", trade_buy)
            y.metric("STRONG WATCH", trade_watch)
            st.caption(f"{trade_errors} data errors · Last scan: {trade_time}")
        else:
            st.info("No Trade Radar results in this session yet.")
        st.page_link("pages/1_Trade_Radar.py", label="Open Trade Radar", icon="↗")

with b:
    with st.container(border=True):
        st.markdown("### 🧱 Flat Base")
        st.caption("Long-base consolidation and breakout setups")
        if isinstance(flat_summary, dict) and flat_summary:
            st.metric("Stocks scanned", flat_count if flat_count is not None else "—")
            x, y = st.columns(2)
            x.metric("Swing", safe_len(flat_swing))
            y.metric("Positional", safe_len(flat_positional))
            st.caption(f"{flat_errors} data errors · Last scan: {flat_time or 'Not available'}")
        else:
            st.info("No Flat Base results in this session yet.")
        st.page_link("pages/2_Flat_Base.py", label="Open Flat Base", icon="↗")

with c:
    with st.container(border=True):
        st.markdown("### 🚀 Momentum Monitor")
        st.caption("Relative strength and sustained market leaders")
        if isinstance(momentum_df, pd.DataFrame) and momentum_time:
            st.metric("Stocks in monitor", len(momentum_df))
            x, y = st.columns(2)
            x.metric("Ready / Near", momentum_ready + momentum_near)
            y.metric("Trend weakening", momentum_weak)
            st.caption(f"{momentum_leaders} strongest leaders · Last scan: {momentum_time}")
        else:
            st.info("No Momentum results in this session yet.")
        st.page_link("pages/3_Momentum_Monitor.py", label="Open Momentum Monitor", icon="↗")



st.divider()
with st.container(border=True):
    st.markdown("### 📈 Long-Term Stock Tracker")
    st.caption("Independent weekly EMA21 reclaim entries and manually recorded long-term holdings")
    st.write("Fresh BUY signals are ranked without an arbitrary cap. Purchased stocks remain in the holdings tracker until the weekly exit rule triggers.")
    st.page_link("pages/4_Long_Term_Stock_Tracker.py", label="Open Long-Term Stock Tracker", icon="↗")

if st.session_state.get("combined_scan_complete"):
    st.success("Latest combined scan completed. Each strategy's own rules and category logic remain separate.")

with st.expander("How the combined scan works"):
    st.write(
        "The combined scan reuses one 1900-calendar-day download per Nifty 200 stock. "
        "Trade Radar receives only its original 400-calendar-day window; Flat Base and "
        "Momentum receive their original 1900-day window. Current F&O eligibility is "
        "checked from Zerodha's NFO instrument master."
    )
    st.caption(
        "Results are held in this Streamlit session. A server restart or new session can clear them. "
        "No orders are placed automatically."
    )
