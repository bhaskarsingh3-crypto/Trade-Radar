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
LOOKBACK_6M_MONTHS = 6
LOOKBACK_12M_MONTHS = 12
VOLATILITY_DAYS = 252
TOP_LEADERS = 30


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
    "This follows the published NSE Nifty200 Momentum 30 momentum-score calculation "
    "for ranking, but is a monitoring tool rather than an official index replication. "
    "It does not calculate index portfolio weights or apply all index eligibility and buffer rules. Only the top 3 per action category are displayed; there is no separate watchlist."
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
    # Keep one completed candle per session so moving averages, breakout
    # baselines and month-end calculations all use the same ordered series.
    df = df.drop_duplicates("date", keep="last").sort_values("date")
    return df.reset_index(drop=True)


def calculate_stock_metrics(symbol, daily):
    close = daily["close"].astype(float).reset_index(drop=True)

    if len(close) < VOLATILITY_DAYS + 1:
        return None, "Insufficient daily history for one-year volatility"

    data = daily[["date", "close"]].copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date").drop_duplicates("date", keep="last")

    # NSE Nifty200 Momentum 30 uses month-end prices:
    # P(M-1)/P(M-7)-1 and P(M-1)/P(M-13)-1.
    monthly_periods = (
        data.groupby(data["date"].dt.to_period("M"))["close"]
        .last()
        .dropna()
    )
    if len(monthly_periods) < LOOKBACK_12M_MONTHS + 1:
        return None, "Insufficient month-end history for 12-month momentum"

    # Use the last fully completed calendar month, never the partial current month.
    latest_daily_date = pd.Timestamp(data["date"].iloc[-1])
    anchor_period = latest_daily_date.to_period("M") - 1

    required_periods = [
        anchor_period,
        anchor_period - LOOKBACK_6M_MONTHS,
        anchor_period - LOOKBACK_12M_MONTHS,
    ]
    if any(period not in monthly_periods.index for period in required_periods):
        return None, "Missing required month-end price for momentum calculation"

    price_ref = float(monthly_periods.loc[anchor_period])
    price_6m = float(monthly_periods.loc[anchor_period - LOOKBACK_6M_MONTHS])
    price_12m = float(monthly_periods.loc[anchor_period - LOOKBACK_12M_MONTHS])

    if min(price_ref, price_6m, price_12m) <= 0:
        return None, "Invalid month-end prices for momentum calculation"

    return_6m = price_ref / price_6m - 1.0
    return_12m = price_ref / price_12m - 1.0

    # NSE methodology: annualised standard deviation of log daily returns
    # over one year, ending at the M-1 month-end observation.
    anchor_rows = data.loc[data["date"].dt.to_period("M") == anchor_period, "date"]
    if anchor_rows.empty:
        return None, "Month-end volatility anchor unavailable"
    anchor_date = anchor_rows.max()
    if data["date"].min() > anchor_date - pd.DateOffset(years=1):
        return None, "Less than one year of listing/history at momentum cut-off"
    close_to_anchor = data.loc[data["date"] <= anchor_date, "close"].astype(float)
    log_returns = np.log(close_to_anchor / close_to_anchor.shift(1)).dropna().tail(VOLATILITY_DAYS)
    if len(log_returns) < VOLATILITY_DAYS:
        return None, "Insufficient one-year daily returns for volatility"

    annual_vol = float(log_returns.std(ddof=1) * np.sqrt(252))
    if not np.isfinite(annual_vol) or annual_vol <= 0:
        return None, "Volatility calculation unavailable"

    risk_adj_6m = return_6m / annual_vol
    risk_adj_12m = return_12m / annual_vol

    ema20_series = close.ewm(span=20, adjust=False).mean()
    ema20 = float(ema20_series.iloc[-1])
    two_closes_below_ema20 = bool(
        len(close) >= 2
        and close.iloc[-1] < ema20_series.iloc[-1]
        and close.iloc[-2] < ema20_series.iloc[-2]
    )
    ma20 = float(close.tail(20).mean())
    ma50 = float(close.tail(50).mean())
    ma200 = float(close.tail(200).mean())
    latest = float(close.iloc[-1])
    previous_50_dma = float(close.iloc[-51:-1].mean()) if len(close) >= 51 else np.nan
    below_50_two_closes = bool(
        len(close) >= 51 and close.iloc[-1] < ma50
        and close.iloc[-2] < previous_50_dma
    )
    rising_50_dma = bool(np.isfinite(previous_50_dma) and ma50 > previous_50_dma)
    trend_ok = latest > ma50 > ma200 and rising_50_dma
    absolute_strength = return_6m > 0 and return_12m > 0

    # Entry triggers use completed daily candles only. Compare today's close/volume
    # with the preceding 20 sessions, excluding the current candle from the baseline.
    has_ohlcv = all(col in daily.columns for col in ["open", "high", "volume"])
    prior = daily.iloc[:-1].tail(20)
    latest_row = daily.iloc[-1]
    prior_high = float(prior["high"].max()) if len(prior) == 20 and has_ohlcv else np.nan
    prior_avg_volume = float(prior["volume"].mean()) if len(prior) == 20 and has_ohlcv else np.nan
    latest_volume = float(latest_row["volume"]) if has_ohlcv and pd.notna(latest_row["volume"]) else np.nan
    volume_multiple = (
        latest_volume / prior_avg_volume
        if np.isfinite(latest_volume) and np.isfinite(prior_avg_volume) and prior_avg_volume > 0
        else np.nan
    )
    breakout_distance_pct = (
        (latest / prior_high - 1.0) * 100
        if np.isfinite(prior_high) and prior_high > 0 else np.nan
    )
    distance_20dma_pct = (latest / ma20 - 1.0) * 100 if ma20 > 0 else np.nan
    breakout = bool(
        np.isfinite(prior_high) and np.isfinite(prior_avg_volume)
        and prior_avg_volume > 0 and latest > prior_high
        and latest_volume >= 1.5 * prior_avg_volume
    )
    near_breakout = bool(
        np.isfinite(prior_high) and prior_high > 0
        and 0 <= (prior_high - latest) / prior_high <= 0.03
    )
    near_20dma = bool(ma20 > 0 and abs(latest / ma20 - 1) <= 0.03)
    bullish_candle = bool(
        has_ohlcv and pd.notna(latest_row["open"])
        and latest_row["close"] > latest_row["open"]
    )
    pullback_setup = near_20dma and bullish_candle
    near_entry = (near_breakout or pullback_setup) and trend_ok and absolute_strength

    return {
        "Symbol": symbol,
        "Latest Date": pd.to_datetime(daily["date"].iloc[-1]).date(),
        "Close": latest,
        "6M Return %": return_6m * 100,
        "12M Return %": return_12m * 100,
        "Risk Adj 6M": risk_adj_6m,
        "Risk Adj 12M": risk_adj_12m,
        "Annual Volatility %": annual_vol * 100,
        "Momentum As Of": anchor_period.to_timestamp("M").date(),
        "20 DMA": ma20,
        "EMA20": ema20,
        "Distance from 20 DMA %": distance_20dma_pct,
        "Distance from 20D High %": breakout_distance_pct,
        "Volume vs 20D Avg": volume_multiple,
        "Two Closes Below EMA20": two_closes_below_ema20,
        "50 DMA": ma50,
        "200 DMA": ma200,
        "Trend Confirmed": trend_ok,
        "Absolute Strength": absolute_strength,
        "Rising 50 DMA": rising_50_dma,
        "Breakout Confirmed": breakout,
        "Near Entry Setup": near_entry,
        "Two Closes Below 50 DMA": below_50_two_closes,
    }, None


def build_momentum_ranking(rows):
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # NSE Nifty200 Momentum 30: standardize the 6M and 12M
    # volatility-adjusted momentum ratios across the eligible universe.
    for source, target in [
        ("Risk Adj 6M", "Z 6M"),
        ("Risk Adj 12M", "Z 12M"),
    ]:
        mean = df[source].mean()
        std = df[source].std(ddof=0)
        df[target] = 0.0 if not np.isfinite(std) or std == 0 else (
            (df[source] - mean) / std
        )

    combined_z = 0.5 * df["Z 6M"] + 0.5 * df["Z 12M"]
    df["Weighted Average Z"] = combined_z
    df["Momentum Score"] = np.where(
        combined_z >= 0,
        1.0 + combined_z,
        1.0 / (1.0 - combined_z)
    )
    df = df.sort_values(
        ["Momentum Score", "12M Return %"],
        ascending=[False, False]
    ).reset_index(drop=True)

    df["Rank"] = np.arange(1, len(df) + 1)

    df["Trend Status"] = np.where(
        df["Two Closes Below 50 DMA"], "WEAKENING",
        np.where(df["Trend Confirmed"], "HEALTHY", "BELOW TREND")
    )
    df["Status"] = "NOT DISPLAYED"

    # Mutually exclusive display groups; retain the full ranking internally
    # so category selection is consistent across the entire eligible universe.
    eligible = df[
        (df["Rank"] <= TOP_LEADERS)
        & df["Absolute Strength"]
        & df["Trend Confirmed"]
    ].copy()
    ready_idx = eligible[eligible["Breakout Confirmed"]].head(3).index
    df.loc[ready_idx, "Status"] = "READY TO BUY"

    remaining = eligible.drop(index=ready_idx)
    near_idx = remaining[remaining["Near Entry Setup"]].head(3).index
    df.loc[near_idx, "Status"] = "NEAR BUY"

    remaining = remaining.drop(index=near_idx)
    strongest_idx = remaining.head(3).index
    df.loc[strongest_idx, "Status"] = "STRONGEST MOMENTUM"

    # Weakening is reserved for structurally deteriorating names, not every
    # stock that happens to sit below a moving average. Keep this list within
    # the top-50 momentum cohort so it flags former leaders losing trend.
    weakening = df[
        (df["Rank"] <= 50)
        & (
            df["Two Closes Below 50 DMA"]
            | (df["50 DMA"] < df["200 DMA"])
            | (~df["Rising 50 DMA"])
        )
    ].sort_values(["Rank", "Momentum Score"], ascending=[True, False]).head(3).index
    df.loc[weakening, "Status"] = "TREND WEAKENING"
    return df


def fmt_pct(value):
    return f"{value:+.1f}%"


def show_table(df):
    if df.empty:
        st.info("No stocks in this group on the latest scan.")
        return

    view = df.copy()
    for col in ["Close", "20 DMA", "EMA20", "50 DMA", "200 DMA"]:
        view[col] = view[col].map(lambda x: f"₹{x:,.2f}")
    for col in ["Distance from 20 DMA %", "Distance from 20D High %"]:
        view[col] = view[col].map(lambda x: f"{x:+.1f}%" if pd.notna(x) else "N/A")
    view["Volume vs 20D Avg"] = view["Volume vs 20D Avg"].map(
        lambda x: f"{x:.2f}x" if pd.notna(x) else "N/A"
    )
    view["Runner Trend"] = np.where(
        view["Two Closes Below EMA20"], "EMA20 weakening", "Above/holding EMA20"
    )
    for col in ["6M Return %", "12M Return %", "Annual Volatility %"]:
        view[col] = view[col].map(fmt_pct)
    view["Momentum Score"] = view["Momentum Score"].map(lambda x: f"{x:.2f}")
    view["Rank"] = view["Rank"].astype(int)

    columns = [
        "Rank", "Symbol", "Status", "Trend Status", "Close", "6M Return %",
        "12M Return %", "Momentum Score", "20 DMA", "EMA20",
        "Distance from 20 DMA %", "Distance from 20D High %",
        "Volume vs 20D Avg", "Runner Trend", "50 DMA", "200 DMA",
        "Momentum As Of", "Latest Date"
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
    st.caption(f"{len(symbols)} Nifty 200 symbols loaded. F&O eligibility is checked from Zerodha's current NFO instrument master when the scan starts.")
else:
    st.caption("Load the Nifty 200 universe to begin.")

st.caption(
    "Scoring follows the published NSE Nifty200 Momentum 30 formula: month-end "
    "6M and 12M returns divided by one-year annualised daily log-return volatility; "
    "cross-sectional z-scores combined 50/50 and converted to a Normalized Momentum "
    "Score. Current Nifty 200 F&O eligibility and one-year history are checked. "
    "The screen displays only the top 3 in each of four action-oriented groups; it is not an official index reconstitution or weight calculation."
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

        try:
            nfo_master = pd.DataFrame(kite.instruments("NFO"))
            required_nfo = {"name", "instrument_type"}
            if not required_nfo.issubset(nfo_master.columns):
                raise ValueError("NFO instrument master is missing underlying or instrument type fields")
            fno_symbols = set(
                nfo_master.loc[
                    nfo_master["instrument_type"].astype(str).str.upper().eq("FUT"),
                    "name"
                ].astype(str).str.strip().str.upper()
            )
            eligible_symbols = [s for s in symbols if s in fno_symbols]
        except Exception as exc:
            st.error(f"Could not verify NSE F&O eligibility. Scan stopped rather than using an incomplete universe: {exc}")
            eligible_symbols = []

        if not eligible_symbols:
            st.error("No eligible Nifty 200 F&O underlyings were found. Check Zerodha's NFO instrument master.")
        else:
            st.info(f"Applying NSE-style eligibility: {len(eligible_symbols)} current Nifty 200 F&O underlyings. Each stock must also have at least one year of history at the momentum cut-off.")

        for i, symbol in enumerate(eligible_symbols, start=1):
            status.write(f"Scanning {symbol} ({i}/{len(eligible_symbols)})...")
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

            progress.progress(i / len(eligible_symbols))
            if i < len(eligible_symbols):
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
    if not df.empty:
        export_df = df.copy()
        csv_data = export_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Download full scan results (CSV)",
            data=csv_data,
            file_name=f"momentum_scan_{datetime.now(IST).strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            help="Exports every successfully scanned and ranked stock, not just the top three shown in each category."
        )

    ready = df[df["Status"] == "READY TO BUY"].head(3).copy() if not df.empty else pd.DataFrame()
    near = df[df["Status"] == "NEAR BUY"].head(3).copy() if not df.empty else pd.DataFrame()
    strongest = df[df["Status"] == "STRONGEST MOMENTUM"].head(3).copy() if not df.empty else pd.DataFrame()
    weakening = df[df["Status"] == "TREND WEAKENING"].head(3).copy() if not df.empty else pd.DataFrame()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ready to buy", len(ready))
    c2.metric("Near buy", len(near))
    c3.metric("Strong momentum", len(strongest))
    c4.metric("Trend weakening", len(weakening))

    ready_tab, near_tab, strong_tab, weak_tab = st.tabs(
        ["READY TO BUY", "NEAR BUY", "STRONGEST MOMENTUM", "TREND WEAKENING"]
    )
    with ready_tab:
        st.caption("Top 3 ranked stocks with a 20-session breakout close and volume at least 1.5x the prior 20-session average. Distance and volume columns help assess whether the move is already extended.")
        show_table(ready)
    with near_tab:
        st.caption("Top 3 ranked stocks approaching a 20-session breakout level or a bullish candle near the 20 DMA.")
        show_table(near)
    with strong_tab:
        st.caption("Top 3 remaining stocks in the top-30 momentum group with positive 6M/12M returns and a healthy rising trend. Runner Trend is an informational EMA20 check, not an automatic exit signal.")
        show_table(strongest)
    with weak_tab:
        st.caption("Up to 3 highest-ranked stocks with a weakening or broken trend structure. Review alerts; these are not automatic sell instructions.")
        show_table(weakening)

    st.divider()
    st.subheader("Inspect any scanned stock")
    st.caption("Search the full scanned universe, including stocks outside the four top-three display groups. This is a detail view only; it does not change rankings or signals.")
    stock_options = sorted(df["Symbol"].dropna().astype(str).unique().tolist()) if not df.empty else []
    if stock_options:
        selected_symbol = st.selectbox("Find a stock", stock_options, key="momentum_stock_detail")
        selected = df.loc[df["Symbol"].astype(str) == selected_symbol].iloc[0]
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Rank / Momentum score", f"#{int(selected['Rank'])} / {selected['Momentum Score']:.2f}")
        d2.metric("Latest close", f"₹{selected['Close']:,.2f}")
        d3.metric("6M / 12M return", f"{selected['6M Return %']:+.1f}% / {selected['12M Return %']:+.1f}%")
        d4.metric("Trend status", str(selected["Trend Status"]))

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("EMA20", f"₹{selected['EMA20']:,.2f}")
        e2.metric("Distance from 20 DMA", f"{selected['Distance from 20 DMA %']:+.1f}%")
        high_gap = selected["Distance from 20D High %"]
        e3.metric("Distance from prior 20D high", f"{high_gap:+.1f}%" if pd.notna(high_gap) else "N/A")
        vol_multiple = selected["Volume vs 20D Avg"]
        e4.metric("Volume vs 20D average", f"{vol_multiple:.2f}x" if pd.notna(vol_multiple) else "N/A")

        context = {
            "READY TO BUY": "A 20-session breakout and volume condition are confirmed by this scan. Check the distance from the 20 DMA and prior high before considering an entry; the label is not an instruction to buy.",
            "NEAR BUY": "The stock is a high-ranked leader near a breakout level or bullish 20-DMA area. Wait for the setup to confirm rather than treating proximity as a buy signal.",
            "STRONGEST MOMENTUM": "This is an established momentum leader, not necessarily a fresh entry. Use the EMA20 and distance readings to avoid chasing an extended move; reassess while the trend remains healthy.",
            "TREND WEAKENING": "The stock is showing deterioration in its trend structure. Review existing exposure and price action; this label is an alert, not an automatic sell instruction.",
        }
        st.info(f"**{selected['Status']} — {selected_symbol}.** {context.get(str(selected['Status']), 'This stock was scanned but is outside the four displayed action groups. Review its rank and trend readings before acting.')}")
    else:
        st.info("No stock metrics are available yet. Run a scan first.")

    if not errors.empty:
        with st.expander(f"Data issues ({len(errors)})"):
            st.dataframe(errors, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Method reference: NSE Indices, Methodology Document for Equity Indices "
    "(March 2026), Nifty200 Momentum 30. Scores use month-end observations and "
    "the published 1-year daily-volatility formula. The monitor applies current F&O "
    "underlying eligibility and a one-year history check, but does not calculate official "
    "free-float weights, stock caps, corporate-action adjustments, or June/December "
    "rank-buffer reconstitution. Zerodha historical closes may not match NSE's official "
    "corporate-action-adjusted index data exactly. Historical results do not guarantee future returns."
)
