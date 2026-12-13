import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks


PAGE_TITLE = "Nifty 200 Momentum Monitor"
HISTORY_DAYS = 1900
REQUEST_DELAY_SECONDS = 0.40
IST = ZoneInfo("Asia/Kolkata")
COMPLETED_CANDLE_CUTOFF = "15:45"
SKIP_RECENT_SESSIONS = 21
LOOKBACK_6M = 126
LOOKBACK_12M = 252
TOP_LEADERS = 30
WATCH_RANK_LIMIT = 50


st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 Nifty 200 Momentum Monitor")
st.caption(
    "Research monitoring page based on established relative + absolute "
    "strength momentum principles. Separate from Flat Base and Trade Radar."
)

st.info(
    "Monitoring only — no automatic orders and no guaranteed BUY signals. "
    "This is a transparent research approximation inspired by published "
    "momentum-index methods, not an exact replication of the Nifty 200 Momentum 30 index."
)


def completed_daily_data(candles):
    if not candles:
        return pd.DataFrame()

    df = pd.DataFrame(candles)
    if df.empty or "date" not in df.columns:
        return pd.DataFrame()

    dates = pd.to_datetime(df["date"], errors="coerce")
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert(IST).dt.tz_localize(None)

    df["date"] = dates
    df = df.dropna(subset=["date"]).sort_values("date").copy()

    now = datetime.now(IST)
    if now.strftime("%H:%M") < COMPLETED_CANDLE_CUTOFF:
        df = df[df["date"].dt.normalize() < pd.Timestamp(now.date())]

    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    return df.reset_index(drop=True)


def calculate_stock_metrics(symbol, daily):
    close = daily["close"].astype(float).reset_index(drop=True)

    # Need one full year plus the skipped most-recent month.
    required = SKIP_RECENT_SESSIONS + LOOKBACK_12M + 1
    if len(close) < required:
        return None, "Insufficient history (need at least 1 year plus 1-month skip)"

    # Standard momentum convention: exclude the most recent month.
    reference_index = len(close) - 1 - SKIP_RECENT_SESSIONS
    price_ref = float(close.iloc[reference_index])
    price_6m = float(close.iloc[reference_index - LOOKBACK_6M])
    price_12m = float(close.iloc[reference_index - LOOKBACK_12M])

    if min(price_ref, price_6m, price_12m) <= 0:
        return None, "Invalid prices for momentum calculation"

    return_6m = price_ref / price_6m - 1.0
    return_12m = price_ref / price_12m - 1.0

    weekly_close = (
        daily.set_index("date")["close"]
        .astype(float)
        .resample("W-FRI")
        .last()
        .dropna()
    )
    weekly_returns = weekly_close.pct_change().dropna().tail(156)
    if len(weekly_returns) < 100:
        return None, "Insufficient weekly history for volatility adjustment"

    annual_vol = float(weekly_returns.std(ddof=1) * np.sqrt(52))
    if not np.isfinite(annual_vol) or annual_vol <= 0:
        return None, "Volatility calculation unavailable"

    risk_adj_6m = return_6m / annual_vol
    risk_adj_12m = return_12m / annual_vol

    ma50 = float(close.tail(50).mean())
    ma200 = float(close.tail(200).mean())
    latest = float(close.iloc[-1])

    below_50_two_closes = bool(
        len(close) >= 2
        and close.iloc[-1] < ma50
        and close.iloc[-2] < float(close.iloc[-52:-2].tail(50).mean())
    )

    trend_ok = latest > ma50 > ma200
    absolute_strength = return_6m > 0 and return_12m > 0

    return {
        "Symbol": symbol,
        "Latest Date": pd.to_datetime(daily["date"].iloc[-1]).date(),
        "Close": latest,
        "6M Return %": return_6m * 100,
        "12M Return %": return_12m * 100,
        "Risk Adj 6M": risk_adj_6m,
        "Risk Adj 12M": risk_adj_12m,
        "Annual Volatility %": annual_vol * 100,
        "50 DMA": ma50,
        "200 DMA": ma200,
        "Trend Confirmed": trend_ok,
        "Absolute Strength": absolute_strength,
        "Two Closes Below 50 DMA": below_50_two_closes,
    }, None


def build_momentum_ranking(rows):
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Cross-sectional standardization, following the published risk-adjusted
    # 6M/12M momentum-score concept. Clip outliers to reduce single-stock distortion.
    for source, target in [
        ("Risk Adj 6M", "Z 6M"),
        ("Risk Adj 12M", "Z 12M"),
    ]:
        mean = df[source].mean()
        std = df[source].std(ddof=0)
        df[target] = 0.0 if not np.isfinite(std) or std == 0 else (
            (df[source] - mean) / std
        ).clip(-3, 3)

    df["Momentum Score"] = 0.5 * df["Z 6M"] + 0.5 * df["Z 12M"]
    df = df.sort_values(
        ["Momentum Score", "12M Return %"],
        ascending=[False, False]
    ).reset_index(drop=True)

    df["Rank"] = np.arange(1, len(df) + 1)

    def classify(row):
        if row["Two Closes Below 50 DMA"]:
            return "TREND WEAKENING"
        if row["Rank"] <= TOP_LEADERS and row["Absolute Strength"] and row["Trend Confirmed"]:
            return "MOMENTUM LEADER"
        if row["Rank"] <= WATCH_RANK_LIMIT and row["Absolute Strength"]:
            return "WATCH"
        return "NOT QUALIFIED"

    df["Status"] = df.apply(classify, axis=1)
    return df


def fmt_pct(value):
    return f"{value:+.1f}%"


def show_table(df):
    if df.empty:
        st.info("No stocks in this group on the latest scan.")
        return

    view = df.copy()
    for col in ["Close", "50 DMA", "200 DMA"]:
        view[col] = view[col].map(lambda x: f"₹{x:,.2f}")
    for col in ["6M Return %", "12M Return %", "Annual Volatility %"]:
        view[col] = view[col].map(fmt_pct)
    view["Momentum Score"] = view["Momentum Score"].map(lambda x: f"{x:.2f}")
    view["Rank"] = view["Rank"].astype(int)

    columns = [
        "Rank", "Symbol", "Status", "Close", "6M Return %",
        "12M Return %", "Momentum Score", "50 DMA", "200 DMA",
        "Latest Date"
    ]
    st.dataframe(
        view[[c for c in columns if c in view.columns]],
        use_container_width=True,
        hide_index=True
    )


st.subheader("Scan universe")
if st.button("Load Nifty 200 universe"):
    try:
        st.session_state["momentum_universe"] = get_nifty200_stocks()
        st.success(
            f'{len(st.session_state["momentum_universe"])} Nifty 200 symbols loaded.'
        )
    except Exception as exc:
        st.error(f"Unable to load Nifty 200: {exc}")

symbols = st.session_state.get("momentum_universe", [])
if symbols:
    st.caption(f"{len(symbols)} symbols ready for scanning.")
else:
    st.caption("Load the Nifty 200 universe to begin.")

st.caption(
    "Scoring: 6-month and 12-month price returns, each excluding the latest "
    "21 sessions; each divided by 3-year weekly return volatility; cross-sectional "
    "z-scores combined equally. The top 30 are the leader cohort, subject to "
    "positive 6M/12M absolute strength and a rising 50/200 DMA trend."
)

scan_clicked = st.button(
    "Run Momentum Scan",
    type="primary",
    use_container_width=True,
    disabled=not bool(symbols)
)

if scan_clicked:
    kite, profile = connect_zerodha()
    if kite is None:
        st.error("Zerodha connection failed. Check API key and access token.")
    else:
        metrics = []
        errors = []
        progress = st.progress(0)
        status = st.empty()

        for i, symbol in enumerate(symbols, start=1):
            status.write(f"Scanning {symbol} ({i}/{len(symbols)})...")
            try:
                token = get_instrument_token(kite, symbol)
                if token is None:
                    errors.append({"Symbol": symbol, "Error": "NSE instrument token not found"})
                else:
                    candles = get_historical_data(
                        kite,
                        token,
                        interval="day",
                        days=HISTORY_DAYS,
                        symbol=symbol
                    )
                    daily = completed_daily_data(candles)
                    if daily.empty:
                        errors.append({"Symbol": symbol, "Error": "No usable daily history"})
                    else:
                        result, reason = calculate_stock_metrics(symbol, daily)
                        if result is not None:
                            metrics.append(result)
                        else:
                            errors.append({"Symbol": symbol, "Error": reason})
            except Exception as exc:
                errors.append({"Symbol": symbol, "Error": str(exc)})

            progress.progress(i / len(symbols))
            if i < len(symbols):
                time.sleep(REQUEST_DELAY_SECONDS)

        ranked = build_momentum_ranking(metrics)
        st.session_state["momentum_results"] = ranked
        st.session_state["momentum_errors"] = pd.DataFrame(errors)
        st.session_state["momentum_scan_time"] = datetime.now(IST).strftime(
            "%d-%b-%Y %I:%M %p"
        )
        status.success("Momentum scan completed.")

if "momentum_results" in st.session_state:
    df = st.session_state["momentum_results"]
    errors = st.session_state.get("momentum_errors", pd.DataFrame())

    st.divider()
    st.subheader("Latest momentum monitor")
    st.caption(f"Last scan: {st.session_state.get('momentum_scan_time', 'N/A')}")

    leaders = df[df["Status"] == "MOMENTUM LEADER"].copy() if not df.empty else pd.DataFrame()
    watches = df[df["Status"] == "WATCH"].copy() if not df.empty else pd.DataFrame()
    weakening = df[df["Status"] == "TREND WEAKENING"].copy() if not df.empty else pd.DataFrame()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stocks ranked", len(df))
    c2.metric("Momentum leaders", len(leaders))
    c3.metric("Watch", len(watches))
    c4.metric("Trend weakening", len(weakening))

    leader_tab, watch_tab, weakening_tab, all_tab = st.tabs(
        ["Momentum Leaders", "Watch", "Trend Weakening", "Full Ranking"]
    )
    with leader_tab:
        st.caption("Top-ranked stocks with positive 6M/12M momentum and price above rising 50/200 DMA.")
        show_table(leaders)
    with watch_tab:
        st.caption("Top 50 by score with positive absolute momentum, but not all leader conditions are met.")
        show_table(watches)
    with weakening_tab:
        st.caption("Two consecutive completed closes below the 50 DMA. Monitoring alert only, not an automatic sell.")
        show_table(weakening)
    with all_tab:
        show_table(df)

    if not errors.empty:
        with st.expander(f"Data issues ({len(errors)})"):
            st.dataframe(errors, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Method reference: NSE Indices Nifty Momentum Factor methodology and "
    "MSCI Momentum Index methodology. The monitor uses a documented approximation "
    "for ranking and does not reproduce official constituent weights, eligibility "
    "rules, or index rebalancing. Historical results do not guarantee future returns."
)
