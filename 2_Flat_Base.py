
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks
from flat_base_quality_engine import detect_flat_base_quality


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

    cutoff_reached = now_ist.strftime("%H:%M") >= COMPLETED_CANDLE_CUTOFF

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
            st.session_state["flat_base_universe"] = get_nifty200_stocks()
            st.success(
                f"Nifty 200 loaded: "
                f"{len(st.session_state['flat_base_universe'])} stocks"
            )
        except Exception as exc:
            st.error(f"Unable to load Nifty 200: {exc}")

    if "flat_base_universe" in st.session_state:
        symbols_to_scan = st.session_state["flat_base_universe"]
        st.caption(f"{len(symbols_to_scan)} stocks ready to scan.")
    else:
        st.caption("Load the Nifty 200 universe to continue.")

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

        for index, symbol in enumerate(symbols_to_scan, start=1):
            status_text.write(
                f"Scanning {symbol} ({index}/{total})..."
            )

            try:
                setups, message = scan_one_stock(kite, symbol)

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

            # Small pause to reduce the chance of hitting API rate limits.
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
                ["_Priority", "Base Position %", "Daily Volume Ratio"],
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
# RESULTS
# ==========================================

if "flat_base_scan_summary" in st.session_state:
    summary = st.session_state["flat_base_scan_summary"]

    st.divider()
    st.subheader("Latest Scan Summary")

    metric_cols = st.columns(4)
    metric_cols[0].metric("Stocks scanned", summary["scanned"])
    metric_cols[1].metric("Base observations", summary["setups"])
    metric_cols[2].metric("No setup", summary["no_setup"])
    metric_cols[3].metric("Errors", summary["errors"])


if (
    "flat_base_results" in st.session_state
    and not st.session_state["flat_base_results"].empty
):
    results = st.session_state["flat_base_results"].copy()

    st.divider()
    st.subheader("Flat Base Results")

    status_filter = st.multiselect(
        "Filter breakout status",
        options=[
            "BREAKOUT CONFIRMED",
            "BREAKOUT - LOW VOLUME",
            "BREAKOUT - VOLUME UNAVAILABLE",
            "BASE FORMING"
        ],
        default=["BREAKOUT CONFIRMED"]
    )

    filtered = results[
        results["Breakout Status"].isin(status_filter)
    ].copy()

    st.caption(
        f"Showing {len(filtered)} base observations across "
        f"{filtered['Symbol'].nunique() if not filtered.empty else 0} stocks."
    )

    if filtered.empty:
        st.warning("No results match the selected status filter.")
    else:
        for symbol in filtered["Symbol"].drop_duplicates():
            stock_rows = filtered[
                filtered["Symbol"] == symbol
            ]

            with st.expander(
                f"{symbol}  ·  {len(stock_rows)} qualifying base(s)",
                expanded=(stock_rows["Breakout Status"] == "BREAKOUT CONFIRMED").any()
            ):
                for _, row in stock_rows.iterrows():
                    st.markdown(
                        f"**{int(row['Base Duration Weeks'])}-week base**"
                    )

                    status = row["Breakout Status"]
                    if status == "BREAKOUT CONFIRMED":
                        st.success(status)
                    elif status == "BASE FORMING":
                        st.info(status)
                    else:
                        st.warning(status)

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Base high / pivot", f"₹{row['Base High']:.2f}")
                    c2.metric("Base width", f"{row['Base Width %']:.2f}%")
                    c3.metric("Base position", f"{row['Base Position %']:.1f}%")

                    c4, c5, c6 = st.columns(3)

                    volume_contraction = row.get("Volume Contraction %")
                    tightening = row.get("Progressive Tightening %")
                    volume_ratio = row.get("Daily Volume Ratio")

                    c4.metric(
                        "Weekly volume change",
                        (
                            f"{volume_contraction:.1f}%"
                            if pd.notna(volume_contraction)
                            else "N/A"
                        )
                    )

                    c5.metric(
                        "Price tightening",
                        (
                            f"{tightening:.1f}%"
                            if pd.notna(tightening)
                            else "N/A"
                        )
                    )

                    c6.metric(
                        "Breakout volume",
                        (
                            f"{volume_ratio:.2f}x"
                            if pd.notna(volume_ratio)
                            else "N/A"
                        )
                    )

                    st.caption(
                        f"Close: ₹{row['Daily Close']:.2f}  |  "
                        f"Base low: ₹{row['Base Low']:.2f}  |  "
                        f"Daily EMA20: ₹{row['Daily EMA20']:.2f}  |  "
                        f"ATR14: ₹{row['Daily ATR14']:.2f}"
                        if pd.notna(row["Daily ATR14"])
                        else (
                            f"Close: ₹{row['Daily Close']:.2f}  |  "
                            f"Base low: ₹{row['Base Low']:.2f}  |  "
                            f"Daily EMA20: ₹{row['Daily EMA20']:.2f}  |  "
                            "ATR14: N/A"
                        )
                    )

                    st.caption(
                        f"Signal date: {pd.to_datetime(row['Signal Date']).strftime('%d-%b-%Y')}  |  "
                        f"Latest completed candle: "
                        f"{pd.to_datetime(row['Latest Candle Date']).strftime('%d-%b-%Y')}"
                    )

                    st.divider()

    with st.expander("View raw scan data"):
        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )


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


st.caption(
    "Research note: multiple base durations on the same stock and signal date "
    "are separate observations. They are not independent market events. "
    "No entry price, target, stop-loss or BUY rating is generated by this page."
)
