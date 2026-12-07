
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks
from flat_base_quality_engine import detect_flat_base_quality
from flat_base_ranking import build_ranked_watchlists


# ==========================================
# FLAT BASE SCANNER V3
# Targets, stop-loss and reward/risk display
# Independent from Trade Radar
# ==========================================

PAGE_TITLE = "Flat Base Scanner"
HISTORY_DAYS = 1900
REQUEST_DELAY_SECONDS = 0.40
MARKET_TIMEZONE = "Asia/Kolkata"
COMPLETED_CANDLE_CUTOFF = "15:45"


st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon="📊",
    layout="wide"
)

st.title("📊 Flat Base Scanner")

st.caption(
    "Independent Nifty 200 scanner | "
    "Selective Swing and Positional opportunities"
)

st.info(
    "Only BUY and STRONG WATCH setups are displayed. "
    "No automatic orders are placed."
)


# ==========================================
# DATA HELPERS
# ==========================================

def remove_incomplete_today_candle(candles):

    if not candles:
        return pd.DataFrame()

    df = pd.DataFrame(candles)

    if df.empty or "date" not in df.columns:
        return pd.DataFrame()

    dates = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    if dates.dt.tz is not None:
        dates = (
            dates.dt.tz_convert(MARKET_TIMEZONE)
            .dt.tz_localize(None)
        )

    df["date"] = dates
    df = df.dropna(subset=["date"]).copy()

    now_ist = datetime.now(
        ZoneInfo(MARKET_TIMEZONE)
    )

    today = pd.Timestamp(now_ist.date())

    cutoff_reached = (
        now_ist.strftime("%H:%M")
        >= COMPLETED_CANDLE_CUTOFF
    )

    if not cutoff_reached:
        df = df[
            df["date"].dt.normalize() < today
        ].copy()

    return (
        df.sort_values("date")
        .reset_index(drop=True)
    )


def scan_one_stock(kite, symbol):

    token = get_instrument_token(
        kite,
        symbol
    )

    if token is None:
        raise ValueError(
            "NSE instrument token not found"
        )

    candles = get_historical_data(
        kite,
        token,
        interval="day",
        days=HISTORY_DAYS
    )

    daily_df = remove_incomplete_today_candle(
        candles
    )

    if daily_df.empty:
        return pd.DataFrame(), "No usable daily candles"

    setups = detect_flat_base_quality(
        daily_df
    )

    if setups is None or setups.empty:
        return pd.DataFrame(), "No qualifying base"

    setups = setups.copy()

    setups.insert(
        0,
        "Symbol",
        symbol
    )

    setups["Latest Candle Date"] = (
        daily_df["date"].iloc[-1]
    )

    return setups, "Setup found"


# ==========================================
# DISPLAY HELPERS
# ==========================================

def safe_number(value, decimals=2, suffix=""):

    try:
        if pd.isna(value):
            return "N/A"

        return (
            f"{float(value):.{decimals}f}{suffix}"
        )

    except (TypeError, ValueError):
        return "N/A"


def safe_price(value):

    number = safe_number(value)

    if number == "N/A":
        return "N/A"

    return f"₹{number}"


def display_trade_levels(row, action):

    entry = row.get("Entry Price")
    stop = row.get("Stop Loss")
    t1 = row.get("T1 Target")
    t2 = row.get("T2 Target")

    rr1 = row.get("Reward Risk Ratio")
    rr2 = row.get("T2 Reward Risk Ratio")

    st.markdown("**Trade plan and projected targets**")

    if action == "STRONG WATCH":

        st.caption(
            "Indicative levels only. Entry is the pivot trigger; "
            "wait for a confirmed breakout before treating this "
            "as an active trade."
        )

    else:

        st.caption(
            "BUY setup: entry uses the latest completed breakout close."
        )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Entry / Trigger",
        safe_price(entry)
    )

    c2.metric(
        "Stop-loss",
        safe_price(stop)
    )

    c3.metric(
        "T1 Target",
        safe_price(t1)
    )

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "T2 Target",
        safe_price(t2)
    )

    c5.metric(
        "T1 Reward/Risk",
        safe_number(rr1, 2, ":1")
    )

    c6.metric(
        "T2 Reward/Risk",
        safe_number(rr2, 2, ":1")
    )

    t1_return = row.get("T1 Reward %")
    t2_return = row.get("T2 Reward %")

    st.caption(
        f"Projected upside from entry: "
        f"T1 {safe_number(t1_return, 2, '%')} | "
        f"T2 {safe_number(t2_return, 2, '%')}"
    )

    st.caption(
        "Targets use the measured-move method. "
        "Actual resistance, price gaps and market conditions "
        "can affect achievable returns."
    )


def display_action_list(frame, action):

    if frame.empty:

        st.caption(
            f"No qualifying {action} setups today."
        )

        return

    for _, row in frame.iterrows():

        symbol = str(
            row.get("Symbol", "N/A")
        )

        duration = row.get(
            "Base Duration Weeks"
        )

        try:
            duration_text = (
                f"{int(duration)} weeks"
            )
        except (TypeError, ValueError):
            duration_text = "N/A"

        score = safe_number(
            row.get("Setup Score"),
            0
        )

        reason = str(
            row.get("Action Reason", "")
        )

        status = str(
            row.get("Breakout Status", "N/A")
        )

        heading = (
            f"{symbol}  |  "
            f"{duration_text}  |  "
            f"Score {score}/100"
        )

        with st.expander(
            heading,
            expanded=False
        ):

            if action == "BUY":
                st.success("BUY")
            else:
                st.info("STRONG WATCH")

            st.markdown(
                f"**Why it qualifies:** {reason}"
            )

            st.caption(
                f"Breakout status: {status}"
            )

            # Main prices

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Latest close",
                safe_price(
                    row.get("Daily Close")
                )
            )

            c2.metric(
                "Base high / Pivot",
                safe_price(
                    row.get("Base High")
                )
            )

            c3.metric(
                "Daily EMA20",
                safe_price(
                    row.get("Daily EMA20")
                )
            )

            # Trade levels

            display_trade_levels(
                row,
                action
            )

            st.divider()

            # Base quality

            st.markdown(
                "**Base quality**"
            )

            c4, c5, c6 = st.columns(3)

            c4.metric(
                "Base width",
                safe_number(
                    row.get("Base Width %"),
                    1,
                    "%"
                )
            )

            c5.metric(
                "Volume contraction",
                safe_number(
                    row.get("Volume Contraction %"),
                    1,
                    "%"
                )
            )

            c6.metric(
                "Half-to-half range contraction",
                safe_number(
                    row.get("Progressive Tightening %"),
                    1,
                    "%"
                )
            )

            # Confirmation

            c7, c8, c9 = st.columns(3)

            c7.metric(
                "Daily volume",
                safe_number(
                    row.get("Daily Volume Ratio"),
                    2,
                    "x"
                )
            )

            c8.metric(
                "Base position",
                safe_number(
                    row.get("Base Position %"),
                    1,
                    "%"
                )
            )

            weekly = str(
                row.get(
                    "Weekly Trend Confirmed",
                    ""
                )
            ).upper() in (
                "TRUE", "1", "YES"
            )

            c9.metric(
                "Weekly trend",
                "Confirmed" if weekly else "Not confirmed"
            )

            # Dates

            signal_date = row.get(
                "Signal Date"
            )

            candle_date = row.get(
                "Latest Candle Date"
            )

            try:
                signal_text = pd.to_datetime(
                    signal_date
                ).strftime("%d-%b-%Y")
            except (TypeError, ValueError):
                signal_text = "N/A"

            try:
                candle_text = pd.to_datetime(
                    candle_date
                ).strftime("%d-%b-%Y")
            except (TypeError, ValueError):
                candle_text = "N/A"

            st.caption(
                f"Signal date: {signal_text} | "
                f"Latest completed candle: {candle_text}"
            )


def display_category(frame, category_name):

    buys = frame[
        frame["Action"] == "BUY"
    ].copy()

    watches = frame[
        frame["Action"] == "STRONG WATCH"
    ].copy()

    st.subheader(
        f"{category_name} opportunities"
    )

    st.caption(
        f"{len(buys)} BUY candidates | "
        f"{len(watches)} STRONG WATCH candidates"
    )

    st.markdown("### 🟢 BUY")

    if buys.empty:

        st.info(
            "No qualifying BUY setups today. "
            "Waiting for confirmed opportunities."
        )

    else:

        display_action_list(
            buys,
            "BUY"
        )

    st.divider()

    st.markdown("### 🔵 STRONG WATCH")

    if watches.empty:

        st.caption(
            "No qualifying Strong Watch setups today."
        )

    else:

        display_action_list(
            watches,
            "STRONG WATCH"
        )


# ==========================================
# SCAN UNIVERSE
# ==========================================

st.subheader("Scan Universe")

universe_choice = st.radio(
    "Choose stocks",
    ["Nifty 200", "Selected stocks"],
    horizontal=True
)

symbols_to_scan = []

if universe_choice == "Nifty 200":

    if st.button("Load Nifty 200 universe"):

        try:

            st.session_state[
                "flat_base_universe"
            ] = get_nifty200_stocks()

            st.success(
                f"Nifty 200 loaded: "
                f"{len(st.session_state['flat_base_universe'])} stocks"
            )

        except Exception as exc:

            st.error(
                f"Unable to load Nifty 200: {exc}"
            )

    if "flat_base_universe" in st.session_state:

        symbols_to_scan = (
            st.session_state["flat_base_universe"]
        )

        st.caption(
            f"{len(symbols_to_scan)} stocks ready to scan."
        )

    else:

        st.caption(
            "Load the Nifty 200 universe to continue."
        )

else:

    manual_symbols = st.text_input(
        "Enter NSE symbols separated by commas",
        placeholder="HINDALCO, SBIN, RELIANCE"
    )

    symbols_to_scan = list(dict.fromkeys(
        item.strip().upper()
        for item in manual_symbols.split(",")
        if item.strip()
    ))


# ==========================================
# SCAN CONTROLS
# ==========================================

st.divider()

col_a, col_b = st.columns(2)

with col_a:

    st.metric(
        "History requested",
        "1,900 days"
    )

with col_b:

    st.metric(
        "Base durations",
        "20–100 weeks"
    )

scan_clicked = st.button(
    "🔍 Scan Flat Base Setups",
    type="primary",
    use_container_width=True,
    disabled=(len(symbols_to_scan) == 0)
)


# ==========================================
# EXECUTE SCAN
# ==========================================

if scan_clicked:

    kite, profile = connect_zerodha()

    if kite is None:

        st.error(
            "Zerodha connection failed. "
            "Check your API key and access token."
        )

    else:

        all_results = []
        errors = []
        no_setup_count = 0

        progress = st.progress(0)
        status_text = st.empty()

        total = len(symbols_to_scan)

        for index, symbol in enumerate(
            symbols_to_scan,
            start=1
        ):

            status_text.write(
                f"Scanning {symbol} ({index}/{total})..."
            )

            try:

                setups, message = scan_one_stock(
                    kite,
                    symbol
                )

                if not setups.empty:

                    all_results.append(setups)

                elif message == "No qualifying base":

                    no_setup_count += 1

                else:

                    errors.append({
                        "Symbol": symbol,
                        "Error": message
                    })

            except Exception as exc:

                errors.append({
                    "Symbol": symbol,
                    "Error": str(exc)
                })

            progress.progress(
                index / total
            )

            if index < total:

                time.sleep(
                    REQUEST_DELAY_SECONDS
                )

        status_text.success(
            "Scan completed."
        )

        if all_results:

            results_df = pd.concat(
                all_results,
                ignore_index=True
            )

            st.session_state[
                "flat_base_results"
            ] = results_df

        else:

            st.session_state[
                "flat_base_results"
            ] = pd.DataFrame()

        st.session_state[
            "flat_base_errors"
        ] = pd.DataFrame(errors)

        st.session_state[
            "flat_base_scan_summary"
        ] = {
            "scanned": total,
            "setups": len(
                st.session_state[
                    "flat_base_results"
                ]
            ),
            "no_setup": no_setup_count,
            "errors": len(errors)
        }


# ==========================================
# SCAN SUMMARY
# ==========================================

if "flat_base_scan_summary" in st.session_state:

    summary = st.session_state[
        "flat_base_scan_summary"
    ]

    st.divider()
    st.subheader("Scan Summary")

    metric_cols = st.columns(3)

    metric_cols[0].metric(
        "Stocks scanned",
        summary["scanned"]
    )

    metric_cols[1].metric(
        "Base observations",
        summary["setups"]
    )

    metric_cols[2].metric(
        "Scan errors",
        summary["errors"]
    )


# ==========================================
# SELECTIVE RESULTS
# ==========================================

if (
    "flat_base_results" in st.session_state
    and not st.session_state[
        "flat_base_results"
    ].empty
):

    results = st.session_state[
        "flat_base_results"
    ].copy()

    try:

        scored, swing, positional = (
            build_ranked_watchlists(results)
        )

        st.divider()
        st.subheader("Qualified Opportunities")

        st.caption(
            "Only the highest-ranked BUY and STRONG WATCH "
            "setups are displayed. Other stocks are hidden."
        )

        tab_swing, tab_positional = st.tabs([
            f"Swing ({len(swing)})",
            f"Positional ({len(positional)})"
        ])

        with tab_swing:

            display_category(
                swing,
                "Swing"
            )

        with tab_positional:

            display_category(
                positional,
                "Positional"
            )

    except Exception as exc:

        st.error(
            f"Unable to create selective watchlists: {exc}"
        )


elif (
    "flat_base_results" in st.session_state
    and st.session_state[
        "flat_base_results"
    ].empty
):

    st.divider()

    st.info(
        "No qualifying flat bases found in this scan."
    )


# ==========================================
# SCAN ERRORS
# ==========================================

if (
    "flat_base_errors" in st.session_state
    and not st.session_state[
        "flat_base_errors"
    ].empty
):

    with st.expander(
        "View scan errors"
    ):

        st.dataframe(
            st.session_state["flat_base_errors"],
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Independent Flat Base research scanner. "
    "BUY requires breakout, volume, trend and T1 reward/risk checks. "
    "STRONG WATCH shows indicative pivot-based levels awaiting confirmation. "
    "Targets are estimates, not guaranteed returns. "
    "No automatic orders are placed."
)
