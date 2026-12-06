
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
# FLAT BASE DIAGNOSTIC SCANNER
# ==========================================

st.set_page_config(
    page_title="Flat Base Scanner",
    page_icon="📈",
    layout="wide"
)

st.title("Flat Base Scanner")
st.caption(
    "Independent research scanner | 20–100 week bases | "
    "Diagnostic mode | No automatic orders"
)

st.info(
    "This scanner reports why stocks qualify or fail. "
    "No strategy thresholds have been relaxed."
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
            "Check Streamlit secrets."
        )
        return None

    kite = KiteConnect(api_key=api_key)

    request_token = st.query_params.get("request_token")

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
                "Zerodha login successful. Update "
                "ZERODHA_ACCESS_TOKEN in Streamlit secrets."
            )
            st.code(new_token)
            return None

        except Exception as error:
            st.error(f"Zerodha login failed: {error}")
            return None

    st.warning("Connect Zerodha to use the scanner.")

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

    if df is None or not isinstance(df, pd.DataFrame):
        return pd.DataFrame()

    if df.empty:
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

    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    today = pd.Timestamp(now.date())

    if now.time() < time(15, 45):
        data = data[
            data[date_column].dt.normalize() < today
        ]

    return data.sort_values(
        date_column
    ).reset_index(drop=True)


# ==========================================
# 3. SYMBOL NORMALISATION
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
            return None, "Instrument token not found"

        daily = get_historical_data(
            kite,
            token,
            interval="day",
            days=1250
        )

        if daily is None:
            return None, "No historical data returned"

        # Convert list response into DataFrame
        if isinstance(daily, list):
            daily = pd.DataFrame(daily)

        if not isinstance(daily, pd.DataFrame):
            return None, (
                "Unexpected historical data format: "
                + type(daily).__name__
            )

        if daily.empty:
            return None, "No historical data returned"

        daily = keep_completed_daily_candles(daily)

        if daily.empty:
            return None, "No completed daily candles"

        return daily, "Data fetched successfully"

    except Exception as error:
        return None, f"Data fetch error: {str(error)[:150]}"


# ==========================================
# 5. ANALYSE STOCK WITH DIAGNOSTICS
# ==========================================

def analyse_stock(symbol):

    daily, fetch_status = fetch_stock_data(symbol)

    if daily is None:

        return (
            pd.DataFrame(),
            {
                "Symbol": symbol,
                "Status": "DATA ERROR",
                "Daily Candles": 0,
                "Weekly Candles": 0,
                "Weekly Trend": "NOT CHECKED",
                "Duration Checks": 0,
                "Base Position Passed": 0,
                "Base Position Failed": 0,
                "Failure Reason": fetch_status
            }
        )

    try:

        result, diagnostic = detect_flat_base_quality(
            daily,
            return_diagnostics=True
        )

        # ADD SYMBOL TO EVERY QUALIFYING BASE RECORD
        if isinstance(result, pd.DataFrame) and not result.empty:

            result = result.copy()

            if "Symbol" in result.columns:
                result["Symbol"] = symbol
            else:
                result.insert(0, "Symbol", symbol)

        diagnostic_row = {
            "Symbol": symbol,
            **diagnostic
        }

        return result, diagnostic_row

    except Exception as error:

        return (
            pd.DataFrame(),
            {
                "Symbol": symbol,
                "Status": "ANALYSIS ERROR",
                "Daily Candles": len(daily),
                "Weekly Candles": 0,
                "Weekly Trend": "NOT CHECKED",
                "Duration Checks": 0,
                "Base Position Passed": 0,
                "Base Position Failed": 0,
                "Failure Reason": str(error)[:200]
            }
        )


# ==========================================
# 6. SCANNER CONTROLS
# ==========================================

if kite is not None:

    st.success("Zerodha Connected")

    try:
        symbols = extract_symbols(
            get_nifty200_stocks()
        )
    except Exception as error:
        symbols = []
        st.error(f"Could not load Nifty 200: {error}")

    if not symbols:

        st.error(
            "Nifty 200 stock list is empty. "
            "Please check universe.py."
        )

    else:

        st.caption(
            f"{len(symbols)} stocks available"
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
            "Run Flat Base Diagnostic Scan",
            type="primary",
            use_container_width=True
        )

        if run_scan:

            if not selected_symbols:

                st.warning("Please select at least one stock.")

            else:

                results = []
                diagnostic_rows = []

                progress = st.progress(0)
                status = st.empty()

                total = len(selected_symbols)

                for index, symbol in enumerate(selected_symbols):

                    status.write(
                        f"Scanning {symbol} ({index + 1}/{total})"
                    )

                    result, diagnostic = analyse_stock(symbol)

                    diagnostic_rows.append(diagnostic)

                    if isinstance(result, pd.DataFrame) and not result.empty:
                        results.append(result)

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
                else:
                    final_df = pd.DataFrame()

                diagnostic_df = pd.DataFrame(
                    diagnostic_rows
                )

                st.session_state[
                    "flat_base_results"
                ] = final_df

                st.session_state[
                    "flat_base_diagnostics"
                ] = diagnostic_df


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

if "flat_base_diagnostics" in st.session_state:

    diagnostic_df = st.session_state[
        "flat_base_diagnostics"
    ]

    final_df = st.session_state.get(
        "flat_base_results",
        pd.DataFrame()
    )

    st.markdown("---")
    st.header("Diagnostic Scan Summary")

    total = len(diagnostic_df)

    qualified = len(
        diagnostic_df[
            diagnostic_df["Status"] == "QUALIFIED"
        ]
    )

    trend_failed = len(
        diagnostic_df[
            diagnostic_df["Weekly Trend"] == "FAILED"
        ]
    )

    data_errors = len(
        diagnostic_df[
            diagnostic_df["Status"].isin(
                ["DATA ERROR", "ANALYSIS ERROR"]
            )
        ]
    )

    insufficient = len(
        diagnostic_df[
            diagnostic_df["Failure Reason"].str.contains(
                "Insufficient",
                case=False,
                na=False
            )
        ]
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Stocks Scanned", total)
    c2.metric("Stocks Qualified", qualified)
    c3.metric("Weekly Trend Failed", trend_failed)

    c4, c5, c6 = st.columns(3)

    c4.metric("Data / Analysis Errors", data_errors)
    c5.metric("Insufficient History", insufficient)

    position_failed = int(
        diagnostic_df["Base Position Failed"]
        .fillna(0).sum()
    )

    c6.metric("Base Position Failures", position_failed)

    st.markdown("### Why stocks did not qualify")

    rejected = diagnostic_df[
        diagnostic_df["Status"] != "QUALIFIED"
    ].copy()

    if rejected.empty:

        st.success("All analysed stocks qualified.")

    else:

        reason_summary = (
            rejected.groupby("Failure Reason")
            .size()
            .reset_index(name="Stock Count")
            .sort_values(
                "Stock Count",
                ascending=False
            )
        )

        st.dataframe(
            reason_summary,
            use_container_width=True,
            hide_index=True
        )

    st.markdown("### Stock-by-stock diagnostics")

    st.dataframe(
        diagnostic_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Diagnostic Results CSV",
        data=diagnostic_df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="flat_base_diagnostics.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.markdown("---")
    st.header("Qualifying Flat Bases")

    if final_df.empty:

        st.warning(
            "No qualifying Flat Base structures found. "
            "Use the diagnostic results above to identify why."
        )

    else:

        confirmed = final_df[
            final_df["Breakout Status"]
            == "BREAKOUT CONFIRMED"
        ]

        low_volume = final_df[
            final_df["Breakout Status"].str.startswith(
                "BREAKOUT - LOW VOLUME"
            )
        ]

        forming = final_df[
            final_df["Breakout Status"] == "BASE FORMING"
        ]

        a, b, c, d = st.columns(4)

        a.metric("Qualifying Bases", len(final_df))
        b.metric("Confirmed Breakouts", len(confirmed))
        c.metric("Low Volume Breakouts", len(low_volume))
        d.metric("Bases Forming", len(forming))

        st.dataframe(
            final_df.sort_values(
                [
                    "Breakout",
                    "Progressive Tightening %",
                    "Volume Contraction %"
                ],
                ascending=[False, False, False],
                na_position="last"
            ),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Qualifying Bases CSV",
            data=final_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="flat_base_qualifying_results.csv",
            mime="text/csv",
            use_container_width=True
        )

else:

    st.info(
        "Run the diagnostic scan to see why stocks qualify or fail."
    )


# ==========================================
# END OF FLAT BASE DIAGNOSTIC SCANNER
# ==========================================
