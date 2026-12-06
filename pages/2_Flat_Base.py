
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
# FLAT BASE SCANNER
# Independent Streamlit page
# Existing Trade Radar scanner remains unchanged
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
    "Independent Nifty 200 research scanner | "
    "Weekly base quality + daily breakout confirmation"
)

st.info(
    "This page identifies Flat Base setups. It does not place orders "
    "or issue automatic BUY recommendations."
)


# ==========================================
# DATA HELPERS
# ==========================================

def remove_incomplete_today_candle(candles):
    """Exclude today's candle until the 3:45 PM IST cutoff."""

    if not candles:
        return pd.DataFrame()

    df = pd.DataFrame(candles)

    if df.empty or "date" not in df.columns:
        return pd.DataFrame()

    dates = pd.to_datetime(df["date"], errors="coerce")

    if dates.dt.tz is not None:
        dates = (
            dates.dt.tz_convert(MARKET_TIMEZONE)
            .dt.tz_localize(None)
        )

    df["date"] = dates
    df = df.dropna(subset=["date"]).copy()

    now_ist = datetime.now(ZoneInfo(MARKET_TIMEZONE))
    today = pd.Timestamp(now_ist.date())

    cutoff_reached = (
        now_ist.strftime("%H:%M") >= COMPLETED_CANDLE_CUTOFF
    )

    if not cutoff_reached:
        df = df[df["date"].dt.normalize() < today].copy()

    return df.sort_values("date").reset_index(drop=True)


def scan_one_stock(kite, symbol):
    """Fetch history and return all qualifying Flat Base durations."""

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


def get_status_priority(status):
    priorities = {
        "BREAKOUT CONFIRMED": 0,
        "BREAKOUT - LOW VOLUME": 1,
        "BREAKOUT - VOLUME UNAVAILABLE": 2,
        "BASE FORMING": 3
    }

    return priorities.get(status, 4)


# ==========================================
# UNIVERSE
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
            st.session_state["flat_base_universe"] = (
                get_nifty200_stocks()
            )

            st.success(
                f"Nifty 200 loaded: "
                f"{len(st.session_state['flat_base_universe'])} stocks"
            )

        except Exception as exc:
            st.error(f"Unable to load Nifty 200: {exc}")

    if "flat_base_universe" in st.session_state:
        symbols_to_scan = st.session_state["flat_base_universe"]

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
        placeholder="e.g. HINDALCO, SBIN, RELIANCE"
    )

    symbols_to_scan = list(dict.fromkeys(
        item.strip().upper()
        for item in manual_symbols.split(",")
        if item.strip()
    ))


# ==========================================
# SCAN
# ==========================================

st.divider()

col_a, col_b = st.columns(2)

with col_a:
    st.metric("History requested", "1,900 days")

with col_b:
    st.metric("Base durations", "20–100 weeks")


scan_clicked = st.button(
    "🔍 Scan Flat Base Setups",
    type="primary",
    use_container_width=True,
    disabled=(len(symbols_to_scan) == 0)
)


if scan_clicked:

    kite, profile = connect_zerodha()

    if kite is None:

        st.error(
            "Zerodha connection failed. Check your API key and access token."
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

            results_df["_Priority"] = results_df[
                "Breakout Status"
            ].apply(get_status_priority)

            results_df = results_df.sort_values(
                [
                    "_Priority",
                    "Base Position %",
                    "Daily Volume Ratio"
                ],
                ascending=[True, False, False],
                na_position="last"
            ).drop(columns=["_Priority"])

            st.session_state["flat_base_results"] = results_df

        else:

            st.session_state["flat_base_results"] = pd.DataFrame()

        st.session_state["flat_base_errors"] = pd.DataFrame(errors)

        st.session_state["flat_base_scan_summary"] = {
            "scanned": total,
            "setups": (
                len(st.session_state["flat_base_results"])
                if not st.session_state["flat_base_results"].empty
                else 0
            ),
            "no_setup": no_setup_count,
            "errors": len(errors)
        }


# ==========================================
# RANKED WATCHLIST DISPLAY
# ==========================================

def safe_number(value, decimals=2, suffix=""):

    try:

        if pd.isna(value):
            return "N/A"

        return f"{float(value):.{decimals}f}{suffix}"

    except (TypeError, ValueError):

        return "N/A"


def display_ranked_watchlist(frame, list_name):

    if frame.empty:

        st.info(
            f"No stocks currently qualify for the {list_name} watchlist."
        )

        return

    st.caption(
        f"{len(frame)} ranked stocks. "
        "Ranking measures setup structure, not a BUY recommendation."
    )

    for rank, (_, row) in enumerate(
        frame.iterrows(),
        start=1
    ):

        symbol = str(row.get("Symbol", "N/A"))
        duration = row.get("Base Duration Weeks")
        score = row.get("Setup Score", 0)
        grade = str(row.get("Setup Grade", "N/A"))
        status = str(row.get("Breakout Status", "N/A"))

        try:
            duration_text = f"{int(duration)}-week"
        except (TypeError, ValueError):
            duration_text = "N/A duration"

        score_text = safe_number(score, 0, "/100")

        heading = (
            f"#{rank}  {symbol}  |  "
            f"{score_text}  |  {grade}  |  {duration_text}"
        )

        with st.expander(
            heading,
            expanded=(rank <= 3)
        ):

            st.markdown(
                f"**Setup score: {score_text} — {grade}**"
            )

            if status == "BREAKOUT CONFIRMED":

                st.success(status)

            elif status == "BASE FORMING":

                st.info(status)

            else:

                st.warning(status)

            base_high = row.get("Base High")
            daily_close = row.get("Daily Close")

            try:

                if (
                    pd.notna(base_high)
                    and pd.notna(daily_close)
                    and float(base_high) > 0
                ):

                    pivot_distance = (
                        (
                            float(base_high)
                            - float(daily_close)
                        )
                        / float(base_high)
                    ) * 100

                    if pivot_distance > 0:

                        pivot_text = (
                            f"{pivot_distance:.2f}% below pivot"
                        )

                    elif pivot_distance < 0:

                        pivot_text = (
                            f"{abs(pivot_distance):.2f}% above pivot"
                        )

                    else:

                        pivot_text = "At pivot"

                else:

                    pivot_text = "N/A"

            except (TypeError, ValueError):

                pivot_text = "N/A"

            st.markdown("**Price and base structure**")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Base width",
                safe_number(row.get("Base Width %"), 1, "%")
            )

            c2.metric(
                "Base position",
                safe_number(row.get("Base Position %"), 1, "%")
            )

            c3.metric(
                "Distance to pivot",
                pivot_text
            )

            c4, c5, c6 = st.columns(3)

            c4.metric(
                "Base high",
                f"₹{safe_number(base_high)}"
            )

            c5.metric(
                "Daily close",
                f"₹{safe_number(daily_close)}"
            )

            c6.metric(
                "Daily EMA20",
                f"₹{safe_number(row.get('Daily EMA20'))}"
            )

            st.markdown("**Setup quality components**")

            c7, c8, c9 = st.columns(3)

            c7.metric(
                "Volume contraction",
                safe_number(
                    row.get("Volume Contraction %"),
                    1,
                    "%"
                )
            )

            c8.metric(
                "Price tightening",
                safe_number(
                    row.get("Progressive Tightening %"),
                    1,
                    "%"
                )
            )

            weekly_confirmed = str(
                row.get("Weekly Trend Confirmed", "")
            ).upper() in ("TRUE", "1", "YES")

            c9.metric(
                "Weekly trend",
                "Confirmed" if weekly_confirmed else "Not confirmed"
            )

            c10, c11, c12 = st.columns(3)

            c10.metric(
                "Breakout volume",
                safe_number(
                    row.get("Daily Volume Ratio"),
                    2,
                    "x"
                )
            )

            c11.metric(
                "Width score",
                safe_number(row.get("Width Score"), 0)
            )

            c12.metric(
                "Volume score",
                safe_number(row.get("Volume Score"), 0)
            )

            st.caption(
                f"Tightening score: "
                f"{safe_number(row.get('Tightening Score'), 0)}  |  "
                f"Position score: "
                f"{safe_number(row.get('Position Score'), 0)}  |  "
                f"Weekly trend score: "
                f"{safe_number(row.get('Weekly Trend Score'), 0)}  |  "
                f"EMA20 score: "
                f"{safe_number(row.get('EMA20 Score'), 0)}"
            )

            st.caption(
                f"Base low: ₹{safe_number(row.get('Base Low'))}  |  "
                f"ATR14: ₹{safe_number(row.get('Daily ATR14'))}"
            )

            signal_date = row.get("Signal Date")
            candle_date = row.get("Latest Candle Date")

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
                f"Signal date: {signal_text}  |  "
                f"Latest completed candle: {candle_text}"
            )


# ==========================================
# RESULTS SUMMARY
# ==========================================

if "flat_base_scan_summary" in st.session_state:

    summary = st.session_state["flat_base_scan_summary"]

    st.divider()
    st.subheader("Latest Scan Summary")

    metric_cols = st.columns(4)

    metric_cols[0].metric(
        "Stocks scanned",
        summary["scanned"]
    )

    metric_cols[1].metric(
        "Base observations",
        summary["setups"]
    )

    metric_cols[2].metric(
        "No setup",
        summary["no_setup"]
    )

    metric_cols[3].metric(
        "Errors",
        summary["errors"]
    )


# ==========================================
# RANKED RESULTS
# ==========================================

if (
    "flat_base_results" in st.session_state
    and not st.session_state["flat_base_results"].empty
):

    results = st.session_state["flat_base_results"].copy()

    st.divider()
    st.subheader("Ranked Flat Base Watchlists")

    try:

        scored, swing_watchlist, positional_watchlist = (
            build_ranked_watchlists(results)
        )

        all_ranked = scored.sort_values(
            ["Setup Score", "Base Width %"],
            ascending=[False, True],
            na_position="last"
        ).reset_index(drop=True)

        st.info(
            "Swing: 20–40 week bases. "
            "Positional: 40–100 week bases. "
            "A 40-week base can appear in both watchlists."
        )

        st.caption(
            "Setup scores are provisional research rankings, "
            "not validated probabilities of success. "
            "A high score alone does not mean the stock is ready to buy."
        )

        tab_swing, tab_positional, tab_all = st.tabs([
            f"Swing ({len(swing_watchlist)})",
            f"Positional ({len(positional_watchlist)})",
            f"All observations ({len(all_ranked)})"
        ])

        with tab_swing:

            display_ranked_watchlist(
                swing_watchlist,
                "Swing"
            )

        with tab_positional:

            display_ranked_watchlist(
                positional_watchlist,
                "Positional"
            )

        with tab_all:

            display_ranked_watchlist(
                all_ranked,
                "All observations"
            )

        with st.expander("View complete scored scan data"):

            st.dataframe(
                scored,
                use_container_width=True,
                hide_index=True
            )

    except Exception as exc:

        st.error(
            f"Unable to create ranked watchlists: {exc}"
        )

        with st.expander("View original scan data"):

            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )


# ==========================================
# SCAN ERRORS
# ==========================================

if (
    "flat_base_errors" in st.session_state
    and not st.session_state["flat_base_errors"].empty
):

    with st.expander("Stocks with scan errors"):

        st.dataframe(
            st.session_state["flat_base_errors"],
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# FOOTER
# ==========================================

st.caption(
    "Research note: Swing and Positional watchlists rank base structure "
    "separately. Breakout status remains a separate confirmation. "
    "A confirmed breakout still requires independent entry, stop-loss "
    "and reward-to-risk checks. No automatic orders are placed."
)
