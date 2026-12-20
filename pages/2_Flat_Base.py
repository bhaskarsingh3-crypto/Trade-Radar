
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
from ui_theme import apply_dashboard_theme
from scan_state import hydrate_scan_results, publish_scan_results


# ==========================================
# FLAT BASE SCANNER V4
# Mobile-first dashboard
# Independent of main Trade Radar
# ==========================================

PAGE_TITLE = "Flat Base Scanner"
HISTORY_DAYS = 1900
REQUEST_DELAY_SECONDS = 0.40
IST = ZoneInfo("Asia/Kolkata")
COMPLETED_CANDLE_CUTOFF = "15:45"

st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon="📊",
    layout="wide"
)

apply_dashboard_theme()
hydrate_scan_results()

st.markdown(
    """
    <div style="padding:20px 22px;margin:4px 0 18px 0;
                border:1px solid #29415E;border-radius:18px;
                background:linear-gradient(120deg,#14263D 0%,#102033 58%,#123B43 100%);
                box-shadow:0 10px 28px rgba(0,0,0,.18);">
      <div style="font-size:12px;letter-spacing:1.7px;font-weight:750;
                  color:#66D9C8;margin-bottom:7px;">BASE &amp; BREAKOUT SCANNER</div>
      <div style="font-size:clamp(25px,3vw,34px);line-height:1.15;
                  font-weight:850;color:#F3F7FC;margin-bottom:8px;">Flat Base</div>
      <div style="font-size:14px;color:#B8C8DC;line-height:1.55;">
        Swing &amp; positional setups · Consolidation quality · Breakout confirmation
      </div>
      <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:15px;">
        <span style="padding:6px 10px;border-radius:20px;background:#1B3A50;
                     color:#8DE6D9;font-size:11px;font-weight:700;">20–100 WEEK BASES</span>
        <span style="padding:6px 10px;border-radius:20px;background:#1B3A50;
                     color:#8DE6D9;font-size:11px;font-weight:700;">VOLUME CONFIRMATION</span>
        <span style="padding:6px 10px;border-radius:20px;background:#27364A;
                     color:#D0D9E6;font-size:11px;font-weight:700;">NO AUTOMATIC ORDERS</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("About this scanner", expanded=False):
    st.write("Research scanner only. No automatic order placement. BUY and STRONG WATCH are rule-based classifications, not guaranteed probabilities of profit.")


# ==========================================
# DATA HELPERS
# ==========================================

def remove_incomplete_today_candle(candles):

    if candles is None or len(candles) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(candles)

    if df.empty or "date" not in df.columns:
        return pd.DataFrame()

    dates = pd.to_datetime(df["date"], errors="coerce")

    if dates.dt.tz is not None:
        dates = (
            dates.dt.tz_convert(IST)
            .dt.tz_localize(None)
        )

    df["date"] = dates
    df = df.dropna(subset=["date"]).copy()

    now = datetime.now(IST)
    today = pd.Timestamp(now.date())

    cutoff_reached = (
        now.strftime("%H:%M") >= COMPLETED_CANDLE_CUTOFF
    )

    if not cutoff_reached:
        df = df[df["date"].dt.normalize() < today].copy()

    return (
        df.sort_values("date")
        .reset_index(drop=True)
    )


def scan_one_stock(kite, symbol):

    token = get_instrument_token(kite, symbol)

    if token is None:
        raise ValueError("NSE instrument token not found")

    candles = get_historical_data(
        kite,
        token,
        interval="day",
        days=HISTORY_DAYS
    )

    daily_df = remove_incomplete_today_candle(candles)

    if daily_df.empty:
        return pd.DataFrame(), "No usable daily candles"

    setups = detect_flat_base_quality(daily_df)

    if setups is None or setups.empty:
        return pd.DataFrame(), "No qualifying base"

    setups = setups.copy()

    setups.insert(0, "Symbol", symbol)
    setups["Latest Candle Date"] = daily_df["date"].iloc[-1]

    return setups, "Setup found"


def safe_number(value, default=None):

    try:
        number = float(value)

        if pd.isna(number):
            return default

        return number

    except (TypeError, ValueError):
        return default


def format_price(value):

    number = safe_number(value)

    if number is None:
        return "N/A"

    return f"₹{number:,.2f}"


def format_percent(value):

    number = safe_number(value)

    if number is None:
        return "N/A"

    return f"{number:.1f}%"


def format_ratio(value):

    number = safe_number(value)

    if number is None:
        return "N/A"

    return f"{number:.2f}:1"


def get_value(row, key, default=None):

    try:
        return row.get(key, default)
    except Exception:
        return default


# ==========================================
# OPPORTUNITY CARD
# ==========================================

def display_opportunity_card(row):

    symbol = get_value(row, "Symbol", "Unknown")
    action = str(get_value(row, "Action", ""))
    score = safe_number(get_value(row, "Setup Score"))
    duration = get_value(row, "Base Duration Weeks", "N/A")
    reason = get_value(row, "Reason", get_value(row, "Classification Reason", ""))

    entry = get_value(row, "Entry Price")
    stop = get_value(row, "Stop Loss")
    target1 = get_value(row, "T1")
    target2 = get_value(row, "T2")
    rr1 = get_value(row, "T1 RR")
    rr2 = get_value(row, "T2 RR")

    with st.container(border=True):
        left, right = st.columns([2, 1])
        with left:
            st.markdown(
                f"<div style='font-size:23px;font-weight:850;color:#F1F5FB'>{symbol}</div>"
                f"<div style='font-size:12px;color:#9FB0C7;margin-top:3px'>{duration}-week base</div>",
                unsafe_allow_html=True
            )
        with right:
            if action.upper() == "BUY":
                st.success("BUY")
            else:
                st.info("STRONG WATCH")

        if score is not None:
            score_col, reason_col = st.columns([1, 2])
            with score_col:
                st.metric("Setup quality", f"{score:.0f}/100")
                st.progress(max(0.0, min(1.0, score / 100)))
            with reason_col:
                st.markdown("**SETUP STATUS**")
                st.write(reason if reason else "Base setup detected")
        elif reason:
            st.caption(str(reason))

        st.divider()
        entry_col, stop_col = st.columns(2)
        entry_col.metric("Entry / Trigger", format_price(entry))
        stop_col.metric("Stop loss", format_price(stop))

        st.markdown(
            "<div style='font-size:12px;font-weight:800;letter-spacing:1px;"
            "color:#2DD4BF;margin:12px 0 7px 0'>PROFIT TARGETS</div>",
            unsafe_allow_html=True
        )
        t1_col, t2_col = st.columns(2)
        t1_col.markdown(
            f"<div style='background:#102B2C;border:1px solid #1B5A55;"
            f"border-radius:12px;padding:12px'>"
            f"<div style='font-size:11px;color:#83D9C9;font-weight:750'>TARGET 1</div>"
            f"<div style='font-size:21px;font-weight:850;color:#5EEAD4;margin:4px 0'>"
            f"{format_price(target1)}</div>"
            f"<div style='font-size:12px;color:#B4C9D0'>Reward / Risk: {format_ratio(rr1)}</div>"
            f"</div>",
            unsafe_allow_html=True
        )
        t2_col.markdown(
            f"<div style='background:#142A35;border:1px solid #28536A;"
            f"border-radius:12px;padding:12px'>"
            f"<div style='font-size:11px;color:#8CC8E8;font-weight:750'>TARGET 2</div>"
            f"<div style='font-size:21px;font-weight:850;color:#7DD3FC;margin:4px 0'>"
            f"{format_price(target2)}</div>"
            f"<div style='font-size:12px;color:#B4C9D0'>Reward / Risk: {format_ratio(rr2)}</div>"
            f"</div>",
            unsafe_allow_html=True
        )

        with st.expander("Base quality & confirmation details"):
            fields = [
                ("Breakout Status", "Breakout Status"),
                ("Weekly Trend", "Weekly Trend Confirmed"),
                ("Base Width", "Base Width %"),
                ("Volume Contraction", "Volume Contraction %"),
                ("Range Contraction", "Progressive Tightening %"),
                ("Base Position", "Base Position %"),
                ("Daily Volume", "Daily Volume Ratio"),
                ("Daily Close", "Daily Close"),
                ("Daily EMA20", "Daily EMA20"),
                ("Base High / Pivot", "Base High"),
                ("Base Low", "Base Low"),
                ("ATR14", "Daily ATR14"),
            ]
            for label, key in fields:
                value = get_value(row, key)
                if value is None:
                    continue
                if isinstance(value, float) and pd.isna(value):
                    continue
                if key == "Weekly Trend Confirmed":
                    value = "Confirmed" if bool(value) else "Not confirmed"
                elif key == "Daily Volume Ratio":
                    value = f"{safe_number(value, 0):.2f}x"
                elif key.endswith("%"):
                    value = format_percent(value)
                elif key in ["Daily Close", "Daily EMA20", "Base High", "Base Low", "Daily ATR14"]:
                    value = format_price(value)
                st.write(f"**{label}:** {value}")


# ==========================================
# CATEGORY DISPLAY
# ==========================================

def display_category(title, category_df):

    st.subheader(title)

    if category_df is None or category_df.empty:
        st.info("No qualifying setups today.")
        return

    buys = category_df[
        category_df["Action"].astype(str).str.upper() == "BUY"
    ]

    watches = category_df[
        category_df["Action"].astype(str).str.upper() == "STRONG WATCH"
    ]

    m1, m2 = st.columns(2)

    m1.metric("BUY", len(buys))
    m2.metric("STRONG WATCH", len(watches))

    if not buys.empty:

        st.markdown("#### 🟢 BUY")

        for _, row in buys.iterrows():
            display_opportunity_card(row)

    if not watches.empty:

        st.markdown("#### 👀 STRONG WATCH")

        for _, row in watches.iterrows():
            display_opportunity_card(row)

    if buys.empty and watches.empty:
        st.info("No qualifying setups today.")


# ==========================================
# SCAN UNIVERSE
# ==========================================

st.subheader("Scan Universe")

scan_mode = st.radio(
    "Choose scan type",
    [
        "Nifty 200",
        "Individual Stock",
        "Multiple Stocks"
    ],
    horizontal=True
)

symbols_to_scan = []

if scan_mode == "Nifty 200":

    if st.button("Load Nifty 200 Universe"):

        try:
            symbols = get_nifty200_stocks()

            st.session_state["flat_base_universe"] = symbols

            st.success(
                f"{len(symbols)} stocks loaded successfully."
            )

        except Exception as exc:
            st.error(f"Unable to load Nifty 200: {exc}")

    symbols_to_scan = st.session_state.get(
        "flat_base_universe",
        []
    )

    if symbols_to_scan:
        st.caption(f"{len(symbols_to_scan)} stocks ready.")

    else:
        st.caption("Load the Nifty 200 universe to continue.")


elif scan_mode == "Individual Stock":

    single_symbol = st.text_input(
        "Enter NSE symbol",
        placeholder="Example: HINDALCO"
    )

    if single_symbol.strip():
        symbols_to_scan = [single_symbol.strip().upper()]


else:

    multiple_symbols = st.text_area(
        "Enter NSE symbols separated by commas",
        placeholder="HINDALCO, SBIN, RELIANCE, INFY"
    )

    symbols_to_scan = list(dict.fromkeys(
        item.strip().upper()
        for item in multiple_symbols.replace("\n", ",").split(",")
        if item.strip()
    ))


# ==========================================
# SCAN SETTINGS
# ==========================================

st.divider()

c1, c2 = st.columns(2)

c1.metric("Historical data", "1,900 days")
c2.metric("Base duration", "20–100 weeks")

scan_clicked = st.button(
    "🔍 Run Flat Base Scan",
    type="primary",
    use_container_width=True,
    disabled=(len(symbols_to_scan) == 0)
)


# ==========================================
# RUN SCAN
# ==========================================

if scan_clicked:

    try:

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

                progress.progress(index / total)

                if index < total:
                    time.sleep(REQUEST_DELAY_SECONDS)

            status_text.success("Scan completed.")

            if all_results:

                results_df = pd.concat(
                    all_results,
                    ignore_index=True
                )

            else:
                results_df = pd.DataFrame()

            st.session_state["flat_base_results"] = results_df
            st.session_state["flat_base_errors"] = pd.DataFrame(errors)

            st.session_state["flat_base_scan_summary"] = {
                "scanned": total,
                "observations": len(results_df),
                "no_setup": no_setup_count,
                "errors": len(errors),
                "scan_time": datetime.now(IST).strftime(
                    "%d-%b-%Y %I:%M %p"
                )
            }

            # Clear previous ranked results before rebuilding.
            st.session_state.pop("flat_base_scored", None)
            st.session_state.pop("flat_base_swing", None)
            st.session_state.pop("flat_base_positional", None)

            if not results_df.empty:

                scored, swing, positional = build_ranked_watchlists(
                    results_df
                )

                st.session_state["flat_base_scored"] = scored
                st.session_state["flat_base_swing"] = swing
                st.session_state["flat_base_positional"] = positional

            publish_scan_results({
                "flat_base_results": results_df,
                "flat_base_errors": pd.DataFrame(errors),
                "flat_base_scan_summary": st.session_state["flat_base_scan_summary"],
                "flat_base_scored": st.session_state.get("flat_base_scored", pd.DataFrame()),
                "flat_base_swing": st.session_state.get("flat_base_swing", pd.DataFrame()),
                "flat_base_positional": st.session_state.get("flat_base_positional", pd.DataFrame()),
            })

    except Exception as exc:

        st.error(f"Scan could not complete: {exc}")


# ==========================================
# SCAN SUMMARY
# ==========================================

if "flat_base_scan_summary" in st.session_state:

    summary = st.session_state["flat_base_scan_summary"]

    st.divider()
    st.subheader("Latest Scan Summary")

    st.caption(f"Last scan: {summary['scan_time']}")

    c1, c2 = st.columns(2)
    c3, c4 = st.columns(2)

    c1.metric("Stocks scanned", summary["scanned"])
    c2.metric("Base observations", summary["observations"])
    c3.metric("No qualifying base", summary["no_setup"])
    c4.metric("Scan errors", summary["errors"])

    swing_df = st.session_state.get(
        "flat_base_swing",
        pd.DataFrame()
    )

    positional_df = st.session_state.get(
        "flat_base_positional",
        pd.DataFrame()
    )

    total_buy = 0
    total_watch = 0

    for category_df in [swing_df, positional_df]:

        if category_df is not None and not category_df.empty:

            total_buy += (
                category_df["Action"].astype(str).str.upper() == "BUY"
            ).sum()

            total_watch += (
                category_df["Action"].astype(str).str.upper()
                == "STRONG WATCH"
            ).sum()

    st.divider()
    st.subheader("Qualified Opportunities")

    a, b = st.columns(2)

    a.metric("Total BUY", int(total_buy))
    b.metric("Total STRONG WATCH", int(total_watch))


# ==========================================
# SWING AND POSITIONAL DASHBOARD
# ==========================================

if (
    "flat_base_swing" in st.session_state
    or "flat_base_positional" in st.session_state
):

    st.divider()

    swing_df = st.session_state.get(
        "flat_base_swing",
        pd.DataFrame()
    )

    positional_df = st.session_state.get(
        "flat_base_positional",
        pd.DataFrame()
    )

    swing_tab, positional_tab = st.tabs(
        ["🏃 Swing", "📈 Positional"]
    )

    with swing_tab:
        display_category("Swing Opportunities", swing_df)

    with positional_tab:
        display_category("Positional Opportunities", positional_df)


# ==========================================
# SCAN ERRORS
# ==========================================

if (
    "flat_base_errors" in st.session_state
    and not st.session_state["flat_base_errors"].empty
):

    with st.expander(
        f"View scan errors ({len(st.session_state['flat_base_errors'])})"
    ):

        st.dataframe(
            st.session_state["flat_base_errors"],
            use_container_width=True,
            hide_index=True
        )
        
# ==========================================
# TEMPORARY SETUP DIAGNOSTICS
# ==========================================

if "flat_base_scored" in st.session_state:

    scored_df = st.session_state["flat_base_scored"]

    if scored_df is not None and not scored_df.empty:

        with st.expander(
            "🔎 Diagnostic: Why did setups qualify or fail?"
        ):

            st.caption(
                "Shows every detected base, including rejected "
                "setups and the exact classification reason."
            )

            diagnostic_columns = [
                "Symbol",
                "Base Duration Weeks",
                "Action",
                "Action Reason",
                "Setup Score",
                "Breakout Status",
                "Weekly Trend Confirmed",
                "Base Width %",
                "Volume Contraction %",
                "Progressive Tightening %",
                "Base Position %",
                "Daily Volume Ratio",
                "Daily Close",
                "Daily EMA20",
                "Base High",
                "Base Low",
                "Daily ATR14",
                "Entry Price",
                "Stop Loss",
                "T1 Target",
                "T2 Target",
                "Reward Risk Ratio",
            ]

            available_columns = [
                col for col in diagnostic_columns
                if col in scored_df.columns
            ]

            diagnostic_df = scored_df[
                available_columns
            ].copy()

            if scan_mode == "Individual Stock":
                diagnostic_df = diagnostic_df[
                    diagnostic_df["Symbol"].astype(str).str.upper()
                    == single_symbol.strip().upper()
                ]

            st.dataframe(
                diagnostic_df,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "HIDDEN = rejected by qualification rules. "
                "STRONG WATCH = setup needs confirmation. "
                "BUY = all BUY conditions passed."
            )



# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Independent Flat Base Scanner | "
    "No automatic orders | "
    "BUY and STRONG WATCH are rule-based classifications, "
    "not guaranteed trading outcomes."
)
