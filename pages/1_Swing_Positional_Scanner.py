import pandas as pd
import streamlit as st

from ui_theme import apply_dashboard_theme
from scan_state import hydrate_scan_results

st.set_page_config(page_title="Swing & Positional Scanner", page_icon="📈", layout="wide")
apply_dashboard_theme()
hydrate_scan_results()

st.title("📈 Swing & Positional Scanner")
st.caption("Trade Radar + Flat Base · Only BUY and STRONG WATCH stocks · Original strategy rules remain independent")\nnav_left, nav_mid, nav_right = st.columns(3)\nnav_left.page_link("app.py", label="Daily Overview")\nnav_mid.page_link("pages/1_Swing_Positional_Scanner.py", label="Swing & Positional")\nnav_right.page_link("pages/3_Momentum_Monitor.py", label="Momentum")\nst.page_link("pages/4_Long_Term_Stock_Tracker.py", label="Long-Term")\n
st.info("Run Scan All from Daily Overview to refresh both strategies together. This page combines their qualifying results; it does not recalculate or change either strategy.")

def _frame(key):
    value = st.session_state.get(key)
    return value.copy() if isinstance(value, pd.DataFrame) else pd.DataFrame()

def _value(row, key, fallback=None):
    value = row.get(key, fallback)
    return value if pd.notna(value) else fallback

candidates = []

trade = _frame("trade_radar_results")
if not trade.empty and "Signal" in trade.columns:
    trade = trade[trade["Signal"].astype(str).str.upper().isin(["BUY", "STRONG WATCH"])]
    for _, row in trade.iterrows():
        candidates.append({
            "Symbol": str(_value(row, "Stock", "")).strip().upper(),
            "Signal": str(_value(row, "Signal", "")).upper(),
            "Strategy": "Trade Radar",
            "Horizon": "Swing / Positional",
            "CMP": _value(row, "Live CMP", _value(row, "Price")),
            "Entry": _value(row, "Entry Trigger"),
            "Stop": _value(row, "Stop-Loss"),
            "T1": _value(row, "Dynamic T1"),
            "T1 RR": _value(row, "T1 Reward/Risk"),
            "T2": _value(row, "Dynamic T2"),
            "T2 RR": _value(row, "T2 Reward/Risk"),
            "Score": _value(row, "Rank Score"),
            "Setup": _value(row, "Setup Type", _value(row, "Entry Readiness", "")),
        })

for key, horizon in [("flat_base_swing", "Swing"), ("flat_base_positional", "Positional")]:
    frame = _frame(key)
    if frame.empty or "Action" not in frame.columns:
        continue
    frame = frame[frame["Action"].astype(str).str.upper().isin(["BUY", "STRONG WATCH"])]
    for _, row in frame.iterrows():
        candidates.append({
            "Symbol": str(_value(row, "Symbol", "")).strip().upper(),
            "Signal": str(_value(row, "Action", "")).upper(),
            "Strategy": "Flat Base",
            "Horizon": horizon,
            "CMP": _value(row, "Daily Close"),
            "Entry": _value(row, "Entry Price"),
            "Stop": _value(row, "Stop Loss"),
            "T1": _value(row, "T1 Target", _value(row, "T1")),
            "T1 RR": _value(row, "Reward Risk Ratio", _value(row, "T1 RR")),
            "T2": _value(row, "T2 Target", _value(row, "T2")),
            "T2 RR": _value(row, "T2 Reward Risk Ratio", _value(row, "T2 RR")),
            "Score": _value(row, "Setup Score"),
            "Setup": _value(row, "Reason", _value(row, "Action Reason", "")),
        })

# Consolidate duplicate symbols in the main shortlist. Preserve every strategy-specific
# plan in the detail table below; never blend scores or entry/exit levels across engines.
by_symbol = {}
for item in candidates:
    if not item["Symbol"]:
        continue
    by_symbol.setdefault(item["Symbol"], []).append(item)

consolidated = []
for symbol, items in by_symbol.items():
    signal = "BUY" if any(x["Signal"] == "BUY" for x in items) else "STRONG WATCH"
    primary = next((x for x in items if x["Signal"] == signal), items[0])
    strategies = sorted({f'{x["Strategy"]} ({x["Horizon"]})' for x in items})
    consolidated.append({
        "Symbol": symbol,
        "Signal": signal,
        "Qualifying Strategy / Strategies": " + ".join(strategies),
        "Plan Source": f'{primary["Strategy"]} · {primary["Horizon"]}',
        "CMP": primary["CMP"],
        "Entry": primary["Entry"],
        "Stop Loss": primary["Stop"],
        "T1": primary["T1"],
        "T1 RR": primary["T1 RR"],
        "T2": primary["T2"],
        "T2 RR": primary["T2 RR"],
        "_plans": items,
    })

buy_rows = [x for x in consolidated if x["Signal"] == "BUY"]
watch_rows = [x for x in consolidated if x["Signal"] == "STRONG WATCH"]
scan_time = st.session_state.get("scan_time", "Not available")

m1, m2, m3 = st.columns(3)
m1.metric("BUY stocks", len(buy_rows))
m2.metric("STRONG WATCH stocks", len(watch_rows))
m3.metric("Unique qualifying stocks", len(consolidated))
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
elif not candidates:
    st.info("The latest scan has no BUY or STRONG WATCH results from either strategy. Other stocks are intentionally hidden.")

buy_tab, watch_tab = st.tabs(["🟢 BUY", "👀 STRONG WATCH"])
with buy_tab:
    show_group("BUY", buy_rows, "buy")
with watch_tab:
    show_group("STRONG WATCH", watch_rows, "watch")

st.caption("Only BUY and STRONG WATCH stocks are shown. Other classifications and rejected stocks are intentionally excluded. Strategy-specific plans remain separate. No automatic orders are placed.")
