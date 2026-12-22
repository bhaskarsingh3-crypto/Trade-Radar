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

# Prominent shortcut to the existing Zerodha login/connect screen.
with st.container(border=True):
    connect_col, help_col = st.columns([2, 3], vertical_alignment="center")
    with connect_col:
        st.page_link(
            "pages/1_Trade_Radar.py",
            label="🔐  CONNECT ZERODHA",
            icon="🔗",
            use_container_width=True,
        )
    with help_col:
        st.caption("Open the Trade Radar connection section to log in or refresh an expired access token.")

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
        Three scanners: Swing & Positional, Momentum and Long-Term.
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:15px;">
        <span style="padding:6px 10px;border-radius:20px;background:#1B3A50;color:#8DE6D9;font-size:11px;font-weight:700;">SWING &amp; POSITIONAL</span>
        <span style="padding:6px 10px;border-radius:20px;background:#1B3A50;color:#8DE6D9;font-size:11px;font-weight:700;">MOMENTUM</span>
        <span style="padding:6px 10px;border-radius:20px;background:#1B3A50;color:#8DE6D9;font-size:11px;font-weight:700;">LONG-TERM</span>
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
    long_term_universe = st.selectbox("Long-Term stock universe", ["Nifty 500", "Nifty 200"], index=0, help="Only Long-Term changes. Swing & Positional stays Nifty 200; Momentum stays F&O.")
    left, right = st.columns([2, 1])
    with left:
        st.caption(f"Swing & Positional: Nifty 200 · Momentum: F&O · Long-Term: {long_term_universe} · Completed candles")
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
                    long_term_universe=long_term_universe,
                )
                # Publish the completed snapshot only after all three engines finish.
                for key, value in results.items():
                    st.session_state[key] = value
                st.session_state["combined_scan_complete"] = True
                publish_scan_results({**results, "combined_scan_complete": True})
                status.success(
                    f"Scan All completed · Swing & Positional: {results['stocks_count']} Nifty 200 stocks · Long-Term: {results.get('lt_scan_count', 0)} {results.get('lt_universe', long_term_universe)} stocks."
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

st.subheader("Three scanner workspaces")
st.caption("Trade Radar and Flat Base are presented together; their calculations remain independent.")
a, b, c = st.columns(3)

with a:
    with st.container(border=True):
        st.markdown("### 📈 Swing & Positional")
        st.caption("Trade Radar + Flat Base · BUY and STRONG WATCH only")
        st.metric("BUY", len(set(
            trade_df.loc[trade_df.get("Signal", pd.Series(dtype=str)).eq("BUY"), "Stock"].dropna().astype(str).str.upper().tolist()
            if isinstance(trade_df, pd.DataFrame) and "Stock" in trade_df else []
        ) | set(
            pd.concat([flat_swing, flat_positional], ignore_index=True).loc[
                lambda x: x.get("Action", pd.Series(dtype=str)).astype(str).str.upper().eq("BUY"), "Symbol"
            ].dropna().astype(str).str.upper().tolist()
            if not flat_swing.empty or not flat_positional.empty else []
        )))
        st.caption("One combined shortlist across both swing/positional strategies.")
        st.page_link("pages/1_Swing_Positional_Scanner.py", label="Open Swing & Positional", icon="↗")

with b:
    with st.container(border=True):
        st.markdown("### 🚀 Momentum")
        st.caption("Relative strength and sustained market leaders")
        if isinstance(momentum_df, pd.DataFrame) and momentum_time:
            st.metric("Stocks in monitor", len(momentum_df))
            st.caption(f"{momentum_leaders} strongest leaders · Last scan: {momentum_time}")
        else:
            st.info("No Momentum results in this session yet.")
        st.page_link("pages/3_Momentum_Monitor.py", label="Open Momentum", icon="↗")

with c:
    with st.container(border=True):
        st.markdown("### 📈 Long-Term")
        st.caption("Weekly EMA21 reclaim entries and long-term holdings")
        lt_df = st.session_state.get("lt_signals", pd.DataFrame())
        if isinstance(lt_df, pd.DataFrame) and st.session_state.get("lt_scan_time"):
            st.metric("Fresh BUY signals", len(lt_df))
            st.caption(f"Last scan: {st.session_state.get('lt_scan_time')}")
        else:
            st.info("No Long-Term results in this session yet.")
        st.page_link("pages/4_Long_Term_Stock_Tracker.py", label="Open Long-Term", icon="↗")

if st.session_state.get("combined_scan_complete"):
    st.success("Latest combined scan completed. Each strategy's own rules and category logic remain separate.")

with st.expander("How the combined scan works"):
    st.write(
        "The combined scan reuses one 1900-calendar-day download per Nifty 200 stock, then downloads any additional Long-Term-only constituents for Nifty 500. "
        "Trade Radar receives only its original 400-calendar-day window; Flat Base and "
        "Momentum receive their original 1900-day window. Long-Term can independently use Nifty 200 or Nifty 500. Current F&O eligibility is "
        "checked from Zerodha's NFO instrument master."
    )
    st.caption(
        "Results are held in this Streamlit session. A server restart or new session can clear them. "
        "No orders are placed automatically."
    )
