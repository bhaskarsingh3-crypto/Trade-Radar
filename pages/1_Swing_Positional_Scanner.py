import pandas as pd
import streamlit as st
from ui_theme import apply_dashboard_theme
from scan_state import hydrate_scan_results
from short_term_strategy import (
    build_short_term_results,
    display_status,
    MAX_POSITIONS,
    POSITION_FRACTION,
    HOLDING_SESSIONS,
    diagnose_short_term_filters,
)

st.set_page_config(page_title="Short-Term Scanner", page_icon="📈", layout="wide")
apply_dashboard_theme()
hydrate_scan_results()
st.sidebar.markdown("[🏠 Daily Overview](/)")
st.sidebar.page_link("pages/1_Swing_Positional_Scanner.py", label="Short-Term", icon="📈")
st.sidebar.page_link("pages/3_Momentum_Monitor.py", label="Momentum", icon="🚀")
st.sidebar.page_link("pages/4_Long_Term_Stock_Tracker.py", label="Long-Term", icon="📊")

st.title("📈 Short-Term Swing Scanner")
st.caption("EMA20 Trend Pullback + ADX(14) > 25 + Nifty 500 breadth ≥ 60% · 20-session holding rule")
rows = st.session_state.get("short_term_signals")
errors = st.session_state.get("short_term_errors", [])
breadth = st.session_state.get("short_term_breadth", {})
if rows is None:
    st.warning("Run Scan All from Daily Overview to load Short-Term results.")
else:
    st.caption(f"Last Scan All: {st.session_state.get('scan_time', 'Not available')} · Completed daily candles only.")
    if breadth:
        if breadth.get("valid"):
            st.metric(
                "Nifty 500 market breadth",
                f"{breadth['breadth_pct']:.1f}%",
                help=f"{breadth['eligible_count']}/{breadth['universe_count']} constituents with valid EMA200 on {breadth['date']}.",
            )
            if breadth["breadth_pct"] < 60:
                st.warning("Market breadth is below 60%. No new Short-Term entries are permitted.")
        else:
            st.error(breadth.get("error", "Nifty 500 breadth is unavailable. Signals are withheld."))
    else:
        st.warning("Market breadth has not been calculated. Run Scan All again.")

    diagnostics = st.session_state.get("short_term_diagnostics")
    if diagnostics:
        with st.expander("Why are there no qualifying stocks? — filter breakdown", expanded=not bool(rows)):
            st.dataframe(pd.DataFrame([{"Filter": k, "Stocks remaining": v} for k, v in diagnostics.items()]), hide_index=True, use_container_width=True)
            st.caption("This shows how many stocks survive each stage. A zero at a stage identifies the filter that is currently most restrictive.")

    if not rows:
        if breadth.get("valid") and breadth.get("breadth_pct", 0) >= 60:
            st.info("No stock currently meets all Short-Term entry filters.")
        else:
            st.info("No new Short-Term entries. The market filter is not satisfied or its data is incomplete.")
    else:
        df = pd.DataFrame(rows)
        df["Status"] = [display_status(row) for row in rows]
        df.insert(0, "Rank", range(1, len(df)+1))
        counts = df["Status"].value_counts()
        a, b, c = st.columns(3)
        a.metric("BUY candidates", int(counts.get("BUY CANDIDATE", 0)))
        b.metric("WAIT", int(counts.get("WAIT", 0)))
        c.metric("Maximum positions", MAX_POSITIONS)
        active = df[df["Status"] != "EXPIRED"]
        st.subheader("Top-ranked candidates")
        st.dataframe(active, hide_index=True, use_container_width=True)
    st.divider()
    st.subheader("Research-based trade rules")
    x, y, z = st.columns(3)
    x.metric("Allocation per position", f"{POSITION_FRACTION:.0%} of NAV")
    y.metric("Maximum simultaneous positions", MAX_POSITIONS)
    z.metric("Exit", f"{HOLDING_SESSIONS} trading sessions")
    st.markdown(
        "- **Entry:** buy at the next trading session's open, only when a BUY CANDIDATE is shown.\n"
        "- **Stock filters:** close above EMA50 above EMA200; EMA50 rising; low touches EMA20 and close recovers above EMA20; close above previous close; ADX(14) above 25.\n"
        "- **Market filter:** at least 60% of eligible Nifty 500 constituents above their own EMA200.\n"
        "- **Ranking:** strongest 63-session momentum; take no more than the top three.\n"
        "- **Exit:** close the position at the end of its 20th trading session. The tested strategy does not use a fixed 3–4% target or ATR stop.\n"
        "- **Sizing:** 20% of portfolio NAV per position; maximum 60% total deployment."
    )
    st.warning(
        "This is a research-backed paper-trading candidate, not a guaranteed-profit system. "
        "The historical sample begins in 2011 and does not include the 2008 crisis. "
        "No automatic orders are placed. Track the actual entry date so the 20-session exit is applied correctly."
    )
    if errors:
        with st.expander(f"Data / calculation warnings ({len(errors)})"):
            st.dataframe(pd.DataFrame(errors), hide_index=True)
