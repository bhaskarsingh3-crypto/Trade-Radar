import pandas as pd
import streamlit as st

from ui_theme import apply_dashboard_theme
from scan_state import hydrate_scan_results

st.set_page_config(page_title="Swing & Positional Scanner", page_icon="📈", layout="wide")
apply_dashboard_theme()
hydrate_scan_results()

st.title("📈 Swing & Positional Scanner")
st.caption("Trade Radar + Flat Base · Only BUY and STRONG WATCH stocks · Original strategy rules remain independent")

st.info("Run Scan All from Daily Overview to refresh both strategies together. This page combines their qualifying results; it does not recalculate or change either strategy.")

from swing_positional_engine import build_swing_positional_shortlist

buy_rows, watch_rows = build_swing_positional_shortlist(
    st.session_state.get("trade_radar_results"),
    st.session_state.get("flat_base_swing"),
    st.session_state.get("flat_base_positional"),
)

scan_time = st.session_state.get("scan_time", "Not available")

m1, m2, m3 = st.columns(3)
m1.metric("BUY stocks", len(buy_rows))
m2.metric("STRONG WATCH stocks", len(watch_rows))
m3.metric("Unique qualifying stocks", len(buy_rows) + len(watch_rows))
st.caption(f"Latest Scan All: {scan_time}")

def show_group(title, rows, key):
    st.subheader(f"{title} · {len(rows)}")
    if not rows:
        st.info(f"No qualifying {title.lower()} stocks in the latest scan.")
        return
    visible = [{k: v for k, v in item.items() if k != "_plans"} for item in rows]
    st.dataframe(pd.DataFrame(visible), use_container_width=True, hide_index=True)
    plans = []
    for item in rows:
        for plan in item["_plans"]:
            plans.append({
                "Symbol": item["Symbol"],
                "Signal": plan["Signal"],
                "Strategy": plan["Strategy"],
                "Horizon": plan["Horizon"],
                "CMP": plan["CMP"],
                "Entry": plan["Entry"],
                "Stop Loss": plan["Stop"],
                "T1": plan["T1"],
                "T1 RR": plan["T1 RR"],
                "T2": plan["T2"],
                "T2 RR": plan["T2 RR"],
                "Setup Score": plan["Score"],
                "Setup": plan["Setup"],
            })
    with st.expander("Strategy-wise entry, stop and target details"):
        st.dataframe(pd.DataFrame(plans), use_container_width=True, hide_index=True)

if not st.session_state.get("combined_scan_complete"):
    st.warning("No completed Scan All snapshot is loaded in this session. Open Daily Overview and run Scan All first.")
elif not buy_rows and not watch_rows:
    st.info("The latest scan has no BUY or STRONG WATCH results from either strategy. Other stocks are intentionally hidden.")

buy_tab, watch_tab = st.tabs(["🟢 BUY", "👀 STRONG WATCH"])
with buy_tab:
    show_group("BUY", buy_rows, "buy")
with watch_tab:
    show_group("STRONG WATCH", watch_rows, "watch")

st.caption("Only BUY and STRONG WATCH stocks are shown. Other classifications and rejected stocks are intentionally excluded. Strategy-specific plans remain separate. No automatic orders are placed.")
