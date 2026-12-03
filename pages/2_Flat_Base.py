

import streamlit as st
import pandas as pd
from datetime import datetime, time
from zoneinfo import ZoneInfo
from kiteconnect import KiteConnect

from zerodha_data import get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks
from flat_base_quality_engine import detect_flat_base_quality


# ==========================================
# FLAT BASE LIVE SCANNER
# Independent research page
# Existing Trade Radar scanner untouched
# ==========================================

st.set_page_config(
    page_title="Flat Base Scanner",
    page_icon="📈",
    layout="wide"
)

st.title("Flat Base Scanner")
st.caption(
    "Independent research scanner | 20–100 week bases | "
    "No automatic order placement"
)

st.info(
    "This page identifies base structures and breakout conditions. "
    "It does not issue automatic BUY orders."
)


# ==========================================
# 1. ZERODHA CONNECTION
# ==========================================

def get_kite_connection():

    try:
        api_key = st.secrets["ZERODHA_API_KEY"]
        api_secret = st.secrets["ZERODHA_API_SECRET"]
        access_token = st.secrets.get(
            "ZERODHA_ACCESS_TOKEN", ""
        )

    except Exception:
        st.error(
            "Zerodha API credentials are missing. "
            "Check your Streamlit secrets."
        )
        return None

    kite = KiteConnect(api_key=api_key)

    request_token = st.query_params.get(
        "request_token"
    )

    if access_token:

        try:
            kite.set_access_token(access_token)
            kite.profile()
            return kite

        except Exception:
            st.warning(
                "Saved Zerodha access token is invalid or expired."
            )

    if request_token:

        try:
            session_data = kite.generate_session(
                request_token,
                api_secret=api_secret
            )

            new_token = session_data["access_token"]

            st.success(
                "Zerodha login successful. "
                "Update ZERODHA_ACCESS_TOKEN in Streamlit secrets "
                "with the new access token, then reload this page."
            )

            st.code(new_token)

            return None

        except Exception as error:
            st.error(
                f"Zerodha login failed: {error}"
            )
            return None

    st.warning("Connect Zerodha to use the Flat Base scanner.")

    st.link_button(
        "Login with Zerodha",
        kite.login_url()
    )

    return None


kite = get_kite_connection()


# ==========================================
# 2. COMPLETED DAILY CANDLES
# ==========================================

def keep_completed_daily_candles(df):

    if df is None or df.empty:
        return pd.DataFrame()

    data = df.copy()

    date_column = None

    for col in data.columns:
        if str(col).strip().lower() == "date":
            date_column = col
            break

    if date_column is None:
        return pd.DataFrame()

    dates = pd.to_datetime(
        data[date_column],
        errors="coerce"
    )

    if dates.dt.tz is not None:
        dates = (
            dates.dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
        )

    data[date_column] = dates
    data = data.dropna(subset=[date_column])

    now = datetime.now(
        ZoneInfo("Asia/Kolkata")
    )

    today = pd.Timestamp(now.date())

    if now.time() < time(15, 45):
        data = data[
            data[date_column].dt.normalize() < today
        ]

    return data.sort_values(
        date_column
    ).reset_index(drop=True)


# ==========================================
# 3. NIFTY 200 SYMBOL NORMALISATION
# ==========================================

def extract_symbols(raw):

    if raw is None:
        return []

    if isinstance(raw, pd.DataFrame):

        possible_columns = [
            "symbol", "Symbol", "tradingsymbol",
            "Tradingsymbol", "ticker", "Ticker"
        ]

        for col in possible_columns:
            if col in raw.columns:
                return sorted(
                    set(
                        raw[col]
                        .dropna()
                        .astype(str)
                        .str.strip()
                        .tolist()
                    )
                )

        return []

    symbols = []

    for item in raw:

        if isinstance(item, str):
            symbol = item

        elif isinstance(item, dict):
            symbol = (
                item.get("symbol")
                or item.get("Symbol")
                or item.get("tradingsymbol")
                or item.get("Tradingsymbol")
            )

        else:
            symbol = None

        if symbol:
            symbols.append(str(symbol).strip())

    return sorted(set(symbols))


# ==========================================
# 4. FETCH STOCK HISTORY
# ==========================================

def fetch_stock_data(symbol):

    try:

        token = get_instrument_token(
            kite,
            symbol
        )

        if not token:
            return None

        # Calendar days, not trading sessions.
        # Longer history is needed for 100-week bases
        # and weekly EMA warm-up.

        daily = get_historical_data(
            kite,
            token,
            interval="day",
            days=1250
        )

        if daily is None or daily.empty:
            return None

        daily = keep_completed_daily_candles(
            daily
        )

        if daily.empty:
            return None

        return daily

    except Exception:
        return None


# ==========================================
# 5. RUN FLAT BASE ANALYSIS
# ==========================================

def analyse_stock(symbol):

    daily = fetch_stock_data(symbol)

    if daily is None or daily.empty:
        return pd.DataFrame()

    try:

        result = detect_flat_base_quality(
            daily
        )

        if result is None or result.empty:
            return pd.DataFrame()

        result.insert(
            0,
            "Symbol",
            symbol
        )

        return result

    except Exception:
        return pd.DataFrame()


# ==========================================
# 6. DISPLAY HELPERS
# ==========================================

def display_value(value, suffix=""):

    if pd.isna(value):
        return "N/A"

    return f"{float(value):,.2f}{suffix}"


def show_candidate(row):

    symbol = row["Symbol"]
    duration = int(row["Base Duration Weeks"])

    breakout_status = row["Breakout Status"]

    st.markdown("---")

    st.subheader(
        f"{symbol}  |  {duration}-Week Base"
    )

    if breakout_status == "BREAKOUT CONFIRMED":
        st.success(breakout_status)

    elif breakout_status.startswith("BREAKOUT"):
        st.warning(breakout_status)

    else:
        st.info(breakout_status)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Daily Close",
        display_value(row["Daily Close"])
    )

    c2.metric(
        "Base High / Pivot",
        display_value(row["Base High"])
    )

    c3.metric(
        "Base Width",
        display_value(row["Base Width %"], "%")
    )

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "Base Position",
        display_value(row["Base Position %"], "%")
    )

    c5.metric(
        "Volume Contraction",
        display_value(row["Volume Contraction %"], "%")
    )

    c6.metric(
        "Progressive Tightening",
        display_value(row["Progressive Tightening %"], "%")
    )

    c7, c8, c9 = st.columns(3)

    c7.metric(
        "Daily Volume Ratio",
        display_value(row["Daily Volume Ratio"], "x")
    )

    c8.metric(
        "Daily EMA20",
        display_value(row["Daily EMA20"])
    )

    c9.metric(
        "Daily ATR14",
        display_value(row["Daily ATR14"])
    )

    with st.expander("More base measurements"):

        details = {
            "Signal Date": row["Signal Date"],
            "Base Duration": f"{duration} weeks",
            "Base Category": row["Base Duration Category"],
            "Base High": row["Base High"],
            "Base Low": row["Base Low"],
            "Base Width %": row["Base Width %"],
            "Weekly Close": row["Weekly Close"],
            "Weekly Trend Confirmed": row["Weekly Trend Confirmed"],
            "First Half Volume": row["First Half Volume"],
            "Second Half Volume": row["Second Half Volume"],
            "Volume Contraction Ratio": row["Volume Contraction Ratio"],
            "First Half Range %": row["First Half Range %"],
            "Second Half Range %": row["Second Half Range %"],
            "Progressive Tightening Ratio": row["Progressive Tightening Ratio"],
            "Breakout Status": breakout_status
        }

        st.json(details)


# ==========================================
# 7. SCANNER CONTROLS
# ==========================================

if kite is not None:

    st.success("Zerodha Connected")

    try:
        symbols = extract_symbols(
            get_nifty200_stocks()
        )
    except Exception as error:
        symbols = []
        st.error(
            f"Could not load Nifty 200 universe: {error}"
        )

    if not symbols:

        st.error(
            "Nifty 200 stock list is empty. "
            "Please check universe.py."
        )

    else:

        st.caption(
            f"{len(symbols)} stocks available in the Nifty 200 universe"
        )

        scan_mode = st.radio(
            "Select scan universe",
            [
                "Full Nifty 200",
                "Selected stocks"
            ],
            horizontal=True
        )

        if scan_mode == "Selected stocks":

            selected_symbols = st.multiselect(
                "Choose stocks",
                options=symbols
            )

        else:
            selected_symbols = symbols

        run_scan = st.button(
            "Run Flat Base Scan",
            type="primary",
            use_container_width=True
        )

        if run_scan:

            if not selected_symbols:

                st.warning(
                    "Please select at least one stock."
                )

            else:

                results = []
                failures = []

                progress = st.progress(0)

                status = st.empty()

                total = len(selected_symbols)

                for index, symbol in enumerate(
                    selected_symbols
                ):

                    status.write(
                        f"Scanning {symbol} "
                        f"({index + 1}/{total})"
                    )

                    result = analyse_stock(symbol)

                    if not result.empty:
                        results.append(result)
                    else:
                        failures.append(symbol)

                    progress.progress(
                        (index + 1) / total
                    )

                status.empty()
                progress.empty()

                if results:

                    final_df = pd.concat(
                        results,
                        ignore_index=True
                    )

                    final_df = final_df.sort_values(
                        [
                            "Breakout",
                            "Progressive Tightening %",
                            "Volume Contraction %"
                        ],
                        ascending=[False, False, False],
                        na_position="last"
                    ).reset_index(drop=True)

                    st.session_state[
                        "flat_base_results"
                    ] = final_df

                    st.session_state[
                        "flat_base_failures"
                    ] = failures

                else:

                    st.session_state[
                        "flat_base_results"
                    ] = pd.DataFrame()

                    st.session_state[
                        "flat_base_failures"
                    ] = failures

        # ==================================
        # 8. DISPLAY SCAN RESULTS
        # ==================================

        if "flat_base_results" in st.session_state:

            final_df = st.session_state[
                "flat_base_results"
            ]

            failures = st.session_state.get(
                "flat_base_failures", []
            )

            if final_df.empty:

                st.warning(
                    "No qualifying Flat Base structures found."
                )

            else:

                confirmed = final_df[
                    final_df["Breakout Status"]
                    == "BREAKOUT CONFIRMED"
                ]

                low_volume = final_df[
                    final_df["Breakout Status"]
                    .str.startswith("BREAKOUT - LOW VOLUME")
                ]

                forming = final_df[
                    final_df["Breakout Status"]
                    == "BASE FORMING"
                ]

                st.markdown("### Scan Summary")

                a, b, c, d = st.columns(4)

                a.metric(
                    "Qualifying Bases",
                    len(final_df)
                )

                b.metric(
                    "Confirmed Breakouts",
                    len(confirmed)
                )

                c.metric(
                    "Low Volume Breakouts",
                    len(low_volume)
                )

                d.metric(
                    "Bases Forming",
                    len(forming)
                )

                st.markdown("### Confirmed Breakouts")

                if confirmed.empty:
                    st.info(
                        "No confirmed breakouts in this scan."
                    )
                else:
                    for _, row in confirmed.iterrows():
                        show_candidate(row)

                st.markdown("### Other Qualifying Bases")

                other = final_df[
                    final_df["Breakout Status"]
                    != "BREAKOUT CONFIRMED"
                ]

                if other.empty:
                    st.info("No other qualifying bases.")
                else:
                    for _, row in other.iterrows():
                        show_candidate(row)

                st.download_button(
                    "Download Full Results CSV",
                    data=final_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="flat_base_scan_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )

            if failures:

                with st.expander(
                    f"Stocks without results / fetch errors ({len(failures)})"
                ):
                    st.write(", ".join(failures))

else:

    st.info(
        "Connect Zerodha above to start scanning."
    )


# ==========================================
# END OF FLAT BASE SCANNER
# ==========================================
