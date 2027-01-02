import streamlit as st
import pandas as pd

from zerodha_data import connect_zerodha
from combined_scanner import run_all_scanners
from ui_theme import apply_dashboard_theme
from scan_state import hydrate_scan_results, publish_scan_results
from short_term_strategy import build_short_term_results, calculate_nifty500_breadth, diagnose_short_term_filters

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
st.sidebar.page_link("app.py", label="Daily Overview", icon="🏠")
st.sidebar.page_link("pages/1_Swing_Positional_Scanner.py", label="Short-Term", icon="📈")
st.sidebar.page_link("pages/3_Momentum_Monitor.py", label="Momentum", icon="🚀")
st.sidebar.page_link("pages/4_Long_Term_Stock_Tracker.py", label="Long-Term", icon="📊")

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
        st.caption("Open the Zerodha connection section to log in or refresh an expired access token.")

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
        Three scanners: Short-Term, Momentum and Long-Term.
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:15px;">
        <span style="padding:6px 10px;border-radius:20px;background:#1B3A50;color:#8DE6D9;font-size:11px;font-weight:700;">SHORT-TERM</span>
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
        "Run one combined scan to refresh Short-Term, Momentum and Long-Term using shared "
        "historical data. Short-Term uses the ADX + Nifty 500 breadth pullback strategy; Momentum and Long-Term retain their existing rules."
    )
    long_term_universe = st.selectbox("Long-Term stock universe", ["Nifty 500", "Nifty 200"], index=0, help="Only Long-Term changes. Short-Term stays Nifty 200; Momentum stays F&O.")
    left, right = st.columns([2, 1])
    with left:
        st.caption(f"Short-Term: Nifty 500 signals + Nifty 500 breadth · Momentum: F&O · Long-Term: {long_term_universe} · Completed candles")
    with right:
        st.caption("Research only · No automatic orders")
    if st.button("🚀  Run Scan All", type="primary", use_container_width=True):
        kite, profile = connect_zerodha()
        if kite is None:
            st.error(
                "Zerodha is not connected or the access token has expired. "
                "Open the Zerodha connection screen, complete the login/token update, then return here."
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
                breadth_info = calculate_nifty500_breadth(
                    results.get("short_term_breadth_history", {}),
                    expected_count=results.get("short_term_breadth_expected", 500),
                )
                short_rows, short_errors = build_short_term_results(
                    results.get("short_term_breadth_history", {}), breadth_info
                )
                results["short_term_breadth"] = breadth_info
                results["short_term_signals"] = short_rows
                results["short_term_errors"] = short_errors
                results["short_term_diagnostics"] = diagnose_short_term_filters(
                    results.get("short_term_breadth_history", {}), breadth_info
                )
                # Publish the completed snapshot only after all three engines finish.
                for key, value in results.items():
                    st.session_state[key] = value
                st.session_state["combined_scan_complete"] = True
                publish_scan_results({**results, "combined_scan_complete": True})
                status.success(
                    f"Scan All completed · Short-Term: Nifty 500 signal universe · Long-Term: {results.get('lt_scan_count', 0)} {results.get('lt_universe', long_term_universe)} stocks."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Combined scan stopped: {exc}")
                st.warning(
                    "The previous completed results, if any, have been retained. "
                    "Check Zerodha connectivity and try again."
                )

momentum_df = st.session_state.get("momentum_results")
momentum_time = st.session_state.get("momentum_scan_time")

def safe_len(value):
    return len(value) if isinstance(value, (pd.DataFrame, list, tuple)) else 0

momentum_counts = momentum_df.get("Status", pd.Series(dtype=str)).value_counts() if isinstance(momentum_df, pd.DataFrame) else pd.Series(dtype=int)
# Canonical Momentum Monitor statuses are BUY / RISING LEADER.
momentum_ready = int(momentum_counts.get("BUY", 0))
momentum_near = 0
momentum_leaders = int(momentum_counts.get("RISING LEADER", 0))
momentum_weak = 0
live_price_error = st.session_state.get("live_price_error")

st.divider()
st.subheader("Latest scan snapshot")
st.caption("Results shown here are from the last saved scan. Browser-local results can be restored when reopening; a dash means no snapshot is loaded.")

c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Short-Term setups", len(st.session_state["short_term_signals"]) if "short_term_signals" in st.session_state else "Not scanned")
with c2:
    st.metric("Momentum leaders", momentum_leaders if isinstance(momentum_df, pd.DataFrame) else "—")
with c3:
    st.metric("Long-Term", "Loaded" if st.session_state.get("lt_scan_time") else "Not scanned")

if live_price_error:
    st.warning(
        "Live CMP could not be refreshed. Technical scanner results are still available; "
        f"check the quote connection before relying on displayed market prices. Details: {live_price_error}"
    )

st.info(
    "Market index quotes and advance/decline breadth are not currently supplied to this overview. "
    "The Short-Term scanner calculates its own Nifty 500 EMA200 breadth filter from constituent price history."
)

st.subheader("Three scanner workspaces")
st.caption("Short-Term, Momentum and Long-Term are independent strategies.")
a, b, c = st.columns(3)

with a:
    with st.container(border=True):
        st.markdown("### 📈 Short-Term")
        st.caption("EMA20 Pullback · ADX25 · Nifty 500 breadth60 · 20-session exit")
        st.page_link("pages/1_Swing_Positional_Scanner.py", label="Open Short-Term", icon="↗")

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
    st.success("Latest combined scan completed. The three scanner strategies remain independent.")

with st.expander("How the combined scan works"):
    st.write(
        "Momentum uses Nifty 200 daily history; Short-Term uses Nifty 500 daily history and breadth; Long-Term uses its selected universe. "
        "Short-Term requires ADX(14) above 25 and Nifty 500 breadth of at least 60%, then ranks completed-candle pullback signals by 63-session momentum. No automatic orders are placed."
    )
    st.caption(
        "Results are saved in this browser after a completed scan; clearing site data, using another browser or private mode can remove access. Raw history and credentials are not saved. "
        "No orders are placed automatically."
    )
