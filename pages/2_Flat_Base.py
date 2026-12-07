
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
# FLAT BASE SCANNER V4
# Mobile-first dashboard
# Independent from main Trade Radar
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


# ==========================================
# THEME / HEADER
# ==========================================

st.title("📊 Flat Base Scanner")

st.caption(
    "Independent research scanner | "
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

    if candles is None or len(candles) == 0:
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
# FORMATTING HELPERS
# ==========================================

def safe_number(value, decimals=2, suffix=""):

    try:
        if pd.isna(value):
            return "N/A"

        return (
            f"{float(value):,.{decimals}f}{suffix}"
        )

    except (TypeError, ValueError):
        return "N/A"


def safe_price(value):

    number = safe_number(value)

    if number == "N/A":
        return "N/A"

    return f"₹{number}"


def safe_date(value):

    try:
        return pd.to_datetime(
            value
        ).strftime("%d %b %Y")

    except (TypeError, ValueError):
        return "N/A"


def is_weekly_confirmed(value):

    return str(value).strip().upper() in (
        "TRUE", "1", "YES"
    )


# ==========================================
# TRADE PLAN DISPLAY
# ==========================================

def display_trade_levels(row, action):

    entry = row.get("Entry Price")
    stop = row.get("Stop Loss")
    t1 = row.get("T1 Target")
    t2 = row.get("T2 Target")

    rr1 = row.get("Reward Risk Ratio")
    rr2 = row.get("T2 Reward Risk Ratio")

    t1_return = row.get("T1 Reward %")
    t2_return = row.get("T2 Reward %")

    st.markdown("#### Trade plan")

    if action == "STRONG WATCH":

        st.caption(
            "Indicative setup only. Wait for breakout confirmation "
            "before treating this as an active trade."
        )

    else:

        st.caption(
            "BUY entry is based on the latest completed breakout close."
        )

    # Two-column layout for better mobile readability.

    c1, c2 = st.columns(2)

    c1.metric(
        "Entry / Trigger",
        safe_price(entry)
    )

    c2.metric(
        "Stop-loss",
        safe_price(stop)
    )

    c3, c4 = st.columns(2)

    c3.metric(
        "T1 Target",
        safe_price(t1)
    )

    c4.metric(
        "T2 Target",
        safe_price(t2)
    )

    c5, c6 = st.columns(2)

    c5.metric(
        "T1 Reward/Risk",
        safe_number(rr1, 2, ":1")
    )

    c6.metric(
        "T2 Reward/Risk",
        safe_number(rr2, 2, ":1")
    )

    st.caption(
        f"Projected upside: "
        f"T1 {safe_number(t1_return, 2, '%')} | "
        f"T2 {safe_number(t2_return, 2, '%')}"
    )

    with st.expander("How targets are calculated"):

        st.write(
            "Targets use the measured-move method based on "
            "the historical base height. Actual resistance, "
            "price gaps and market conditions can affect "
            "achievable returns."
        )


# ==========================================
# BASE QUALITY DETAILS
# ==========================================

def display_base_quality(row):

    with st.expander("View base quality and confirmation"):

        st.markdown("**Base structure**")

        c1, c2 = st.columns(2)

        c1.metric(
            "Base width",
            safe_number(
                row.get("Base Width %"),
                1,
                "%"
            )
        )

        c2.metric(
            "Base position",
            safe_number(
                row.get("Base Position %"),
                1,
                "%"
            )
        )

        c3, c4 = st.columns(2)

        c3.metric(
            "Volume contraction",
            safe_number(
                row.get("Volume Contraction %"),
                1,
                "%"
            )
        )

        c4.metric(
            "Range contraction",
            safe_number(
                row.get("Progressive Tightening %"),
                1,
                "%"
            )
        )

        st.markdown("**Breakout confirmation**")

        c5, c6 = st.columns(2)

        c5.metric(
            "Daily volume",
            safe_number(
                row.get("Daily Volume Ratio"),
                2,
                "x"
            )
        )

        weekly = is_weekly_confirmed(
            row.get("Weekly Trend Confirmed")
        )

        c6.metric(
            "Weekly trend",
            "Confirmed" if weekly else "Not confirmed"
        )

        c7, c8 = st.columns(2)

        c7.metric(
            "Daily EMA20",
            safe_price(
                row.get("Daily EMA20")
            )
        )

        c8.metric(
            "Latest close",
            safe_price(
                row.get("Daily Close")
            )
        )

        st.caption(
            f"Signal date: {safe_date(row.get('Signal Date'))} | "
            f"Latest completed candle: "
            f"{safe_date(row.get('Latest Candle Date'))}"
        )


# ==========================================
# OPPORTUNITY CARDS
# ==========================================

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
            duration_text = f"{int(duration)} weeks"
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
            f"{symbol}  |  {duration_text}  |  "
            f"{score}/100"
        )

        with st.container(border=True):

            if action == "BUY":
                st.success(f"🟢 BUY  |  {heading}")
            else:
                st.info(f"🔵 STRONG WATCH  |  {heading}")

            st.caption(
                f"Breakout status: {status}"
            )

            st.write(
                f"**Why it qualifies:** {reason}"
            )

            c1, c2 = st.columns(2)

            c1.metric(
                "Latest close",
                safe_price(
                    row.get("Daily Close")
                )
            )

            c2.metric(
                "Base pivot",
                safe_price(
                    row.get("Base High")
                )
            )

            display_trade_levels(
                row,
                action
            )

            display_base_quality(row)


# ==========================================
# CATEGORY DISPLAY
# ==========================================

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

    c1, c2 = st.columns(2)

    c1.metric(
        "BUY",
        len(buys)
    )

    c2.metric(
        "STRONG WATCH",
        len(watches)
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
    "Choose scan mode",
    [
        "Nifty 200",
        "Individual Stock",
        "Multiple Stocks"
    ],
    horizontal=True
)

symbols_to_scan = []


if universe_choice == "Nifty 200":

    if st.button("Load Nifty 200 universe"):

        try:

            universe = get_nifty200_stocks()

            st.session_state[
                "flat_base_universe"
            ] = universe

            st.success(
                f"{len(universe)} stocks loaded."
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


elif universe_choice == "Individual Stock":

    individual_symbol = st.text_input(
        "Enter NSE symbol",
        placeholder="Example: GAIL"
    )

    if individual_symbol.strip():

        symbols_to_scan = [
            individual_symbol.strip().upper()
        ]

    st.caption(
        "Scans one stock using the same Flat Base rules."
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

    st.caption(
        f"{len(symbols_to_scan)} unique symbols entered."
    )


# ==========================================
# SCAN SETTINGS
# ==========================================

st.divider()

st.subheader("Scan settings")

c1, c2 = st.columns(2)

c1.metric(
    "History requested",
    "1,900 days"
)

c2.metric(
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

        else:

            results_df = pd.DataFrame()

        st.session_state[
            "flat_base_results"
        ] = results_df

        st.session_state[
            "flat_base_errors"
        ] = pd.DataFrame(errors)

        st.session_state[
            "flat_base_scan_summary"
        ] = {
            "scanned": total,
            "setups": len(results_df),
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

    c1, c2 = st.columns(2)

    c1.metric(
        "Stocks scanned",
        summary["scanned"]
    )

    c2.metric(
        "Base observations",
        summary["setups"]
    )

    c3, c4 = st.columns(2)

    c3.metric(
        "No qualifying base",
        summary["no_setup"]
    )

    c4.metric(
        "Scan errors",
        summary["errors"]
    )


# ==========================================
# SELECTIVE RESULTS
# ==========================================

if "flat_base_results" in st.session_state:

    results = st.session_state[
        "flat_base_results"
    ].copy()

    if results.empty:

        st.divider()

        st.info(
            "No qualifying flat bases found in this scan."
        )

    else:

        try:

            scored, swing, positional = (
                build_ranked_watchlists(results)
            )

            swing_buys = len(
                swing[swing["Action"] == "BUY"]
            )

            swing_watches = len(
                swing[swing["Action"] == "STRONG WATCH"]
            )

            positional_buys = len(
                positional[positional["Action"] == "BUY"]
            )

            positional_watches = len(
                positional[
                    positional["Action"] == "STRONG WATCH"
                ]
            )

            total_buys = (
                swing_buys + positional_buys
            )

            total_watches = (
                swing_watches + positional_watches
            )

            st.divider()
            st.subheader("Qualified Opportunities")

            st.caption(
                "Only the highest-ranked BUY and STRONG WATCH "
                "setups are displayed."
            )

            # Overall opportunity summary

            c1, c2 = st.columns(2)

            c1.metric(
                "Total BUY",
                total_buys
            )

            c2.metric(
                "Total STRONG WATCH",
                total_watches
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


# ==========================================
# SCAN ERRORS
# ==========================================

if (
    "flat_base_errors" in st.session_state
    and not st.session_state[
        "flat_base_errors"
    ].empty
):

    with st.expander("View scan errors"):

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
    "STRONG WATCH shows indicative levels awaiting confirmation. "
    "Targets are estimates, not guaranteed returns. "
    "No automatic orders are placed."
)
