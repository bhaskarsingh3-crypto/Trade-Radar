
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks
from flat_base_quality_engine import detect_flat_base_quality


st.set_page_config(
    page_title="Flat Base Scanner",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Flat Base Scanner")
st.caption("Independent research scanner | Existing Trade Radar scanner remains unchanged")

st.info(
    "This page identifies possible flat-base structures for research. "
    "It does not generate BUY recommendations, targets, stop-loss orders, or place trades."
)

IST = ZoneInfo("Asia/Kolkata")


def remove_incomplete_today_candle(data):
    """Exclude today's candle before 3:45 PM IST."""
    if data is None or len(data) == 0:
        return data

    df = data.copy()
    if "date" not in df.columns:
        return df

    dates = pd.to_datetime(df["date"], errors="coerce")
    now = datetime.now(IST)
    today = now.date()

    # Zerodha timestamps may be timezone-aware or timezone-naive.
    if getattr(dates.dt, "tz", None) is not None:
        candle_dates = dates.dt.tz_convert(IST).dt.date
    else:
        candle_dates = dates.dt.date

    if now.time() < datetime.strptime("15:45", "%H:%M").time():
        df = df.loc[candle_dates < today].copy()

    return df.reset_index(drop=True)


def run_one_symbol(kite, symbol):
    token = get_instrument_token(kite, symbol)
    if not token:
        raise RuntimeError("Instrument token not found")

    end_date = datetime.now(IST).date()
    start_date = end_date - timedelta(days=1900)

    daily = get_historical_data(
        kite,
        token,
        start_date,
        end_date,
        interval="day",
    )

    if daily is None or len(daily) == 0:
        raise RuntimeError("No historical data returned")

    daily = remove_incomplete_today_candle(pd.DataFrame(daily))

    if daily is None or len(daily) < 350:
        raise RuntimeError("Insufficient completed daily history")

    result = detect_flat_base_quality(daily)

    if result is None:
        return []

    if isinstance(result, pd.DataFrame):
        records = result.to_dict("records")
    elif isinstance(result, dict):
        records = [result]
    elif isinstance(result, list):
        records = result
    else:
        raise RuntimeError("Unexpected result returned by quality engine")

    for row in records:
        if isinstance(row, dict):
            row.setdefault("Symbol", symbol)

    return records


with st.sidebar:
    st.header("Scan settings")
    universe_choice = st.radio(
        "Stocks to scan",
        ["Nifty 200", "Enter symbols"],
        index=0,
    )

    custom_symbols = ""
    if universe_choice == "Enter symbols":
        custom_symbols = st.text_area(
            "Symbols (comma-separated)",
            placeholder="RELIANCE, HDFCBANK, SBIN",
        )

    run_scan = st.button("Run Flat Base Scan", type="primary", use_container_width=True)

st.caption("Uses completed daily candles and the independent flat-base quality engine.")

if run_scan:
    try:
        with st.spinner("Connecting to Zerodha..."):
            kite = connect_zerodha()

        if universe_choice == "Nifty 200":
            symbols = get_nifty200_stocks()
        else:
            symbols = [
                item.strip().upper()
                for item in custom_symbols.replace("\n", ",").split(",")
                if item.strip()
            ]

        symbols = list(dict.fromkeys(symbols))

        if not symbols:
            st.error("No symbols selected.")
            st.stop()

        all_rows = []
        errors = []

        progress = st.progress(0)
        status = st.empty()

        for index, symbol in enumerate(symbols):
            status.write(f"Scanning {symbol} ({index + 1}/{len(symbols)})")
            try:
                rows = run_one_symbol(kite, symbol)
                all_rows.extend(rows)
            except Exception as exc:
                errors.append({"Symbol": symbol, "Error": str(exc)})

            progress.progress((index + 1) / len(symbols))
            time.sleep(0.4)

        status.empty()
        progress.empty()

        if all_rows:
            results = pd.DataFrame(all_rows)

            # Keep the most recent row per symbol when the engine returns
            # multiple base-duration candidates for the same stock.
            if "Signal Date" in results.columns:
                results = results.sort_values("Signal Date", ascending=False)

            st.session_state["flat_base_results"] = results.reset_index(drop=True)
        else:
            st.session_state["flat_base_results"] = pd.DataFrame()

        st.session_state["flat_base_errors"] = errors
        st.session_state["flat_base_scan_time"] = datetime.now(IST).strftime(
            "%d-%m-%Y %I:%M:%S %p"
        )

    except Exception as exc:
        st.error(f"Scan could not start: {exc}")

if "flat_base_results" in st.session_state:
    results = st.session_state["flat_base_results"]
    errors = st.session_state.get("flat_base_errors", [])

    st.divider()
    st.subheader("Latest scan results")
    st.caption(f"Scan completed: {st.session_state.get('flat_base_scan_time', '—')}")

    if not results.empty:
        status_column = "Breakout Status" if "Breakout Status" in results.columns else None

        if status_column:
            statuses = ["All"] + sorted(
                str(value)
                for value in results[status_column].dropna().unique()
            )
            selected_status = st.selectbox("Filter by breakout status", statuses)
            if selected_status != "All":
                results = results[
                    results[status_column].astype(str) == selected_status
                ]

        st.metric("Matching records", len(results))

        preferred_columns = [
            "Symbol",
            "Signal Date",
            "Base Duration Weeks",
            "Weekly Trend Confirmed",
            "Base Position %",
            "Base Width %",
            "Volume Contraction %",
            "Progressive Tightening %",
            "Daily Volume Ratio",
            "Breakout Status",
        ]
        visible_columns = [col for col in preferred_columns if col in results.columns]

        if visible_columns:
            st.dataframe(
                results[visible_columns],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.dataframe(results, use_container_width=True, hide_index=True)

        st.subheader("Stock details")
        for _, row in results.iterrows():
            symbol = row.get("Symbol", "Unknown")
            title = f"{symbol} — {row.get('Breakout Status', 'Flat-base candidate')}"
            with st.expander(title):
                for key, value in row.items():
                    st.write(f"**{key}:** {value}")
    else:
        st.warning("No flat-base candidates were returned in the latest scan.")

    if errors:
        with st.expander(f"Stocks with errors ({len(errors)})"):
            st.dataframe(pd.DataFrame(errors), use_container_width=True, hide_index=True)
