import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks
from ui_theme import apply_dashboard_theme
from supertrend import calculate_supertrend


PAGE_TITLE = "Nifty 200 Momentum Monitor"
# Integration branch: emerging-leader watchlist and manual position-management tracker.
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

apply_dashboard_theme()

st.title("🚀 Momentum Monitor")
st.caption("Nifty 200 · Relative and absolute strength · Designed to track sustained leaders")

with st.expander("About this scanner and its limitations", expanded=False):
    st.write("Monitoring only — no automatic orders or guaranteed BUY signals. The momentum score follows the published NSE Nifty200 Momentum 30 ranking calculation, but this is not an official index replication: it does not calculate index portfolio weights or apply every eligibility and buffer rule. Only the top 3 per action category are displayed.")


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

    # Descriptive long-term leader / runner context. RSI is displayed, never
    # used as a hard filter; Supertrend is a reference trailing line, not an
    # automatic sell instruction (the scanner does not know the user's entry).
    rsi_delta = close.diff()
    avg_gain = rsi_delta.clip(lower=0).ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()
    avg_loss = (-rsi_delta.clip(upper=0)).ewm(
        alpha=1 / 14, adjust=False, min_periods=14
    ).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi14 = float((100 - 100 / (1 + rs)).iloc[-1])
    st_data = calculate_supertrend(daily, period=10, multiplier=2)
    supertrend_value = float(st_data["Supertrend"].iloc[-1])
    supertrend_bullish = bool(st_data["ST_Bullish"].iloc[-1])
    runner_trend = (
        "ABOVE SUPERTREND" if supertrend_bullish and latest >= supertrend_value
        else "BELOW SUPERTREND"
    )

    # Entry triggers use completed daily candles only. Compare today's close/volume
    # with the preceding 20 sessions, excluding the current candle from the baseline.
    has_ohlcv = all(col in daily.columns for col in ["open", "high", "volume"])
    prior = daily.iloc[:-1].tail(20)
    latest_row = daily.iloc[-1]
    prior_high = float(prior["high"].max()) if len(prior) == 20 and has_ohlcv else np.nan
    prior_avg_volume = float(prior["volume"].mean()) if len(prior) == 20 and has_ohlcv else np.nan
    latest_volume = float(latest_row["volume"]) if has_ohlcv and pd.notna(latest_row["volume"]) else np.nan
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
        "50 DMA": ma50,
        "200 DMA": ma200,
        "Trend Confirmed": trend_ok,
        "Absolute Strength": absolute_strength,
        "Rising 50 DMA": rising_50_dma,
        "RSI 14": rsi14,
        "Supertrend 10,2": supertrend_value,
        "Runner Trend": runner_trend,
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


def build_emerging_leaders(daily_history, current_ranked):
    """Rank improving stocks outside the established top-30 cohort.

    Uses completed month-end cross-sectional ranks; no look-ahead data.
    This is a watchlist only, never a BUY signal.
    """
    if current_ranked.empty or not daily_history:
        return pd.DataFrame()

    monthly_rows = []
    monthly_by_symbol = {}
    for symbol, daily in daily_history.items():
        data = daily[["date", "close"]].copy()
        data["date"] = pd.to_datetime(data["date"])
        data = data.sort_values("date").drop_duplicates("date", keep="last")
        monthly = data.groupby(data["date"].dt.to_period("M"))["close"].last().dropna()
        monthly_by_symbol[symbol] = (data, monthly)

    all_periods = sorted(set(p for _, monthly in monthly_by_symbol.values() for p in monthly.index))
    for period in all_periods:
        for symbol, (data, monthly) in monthly_by_symbol.items():
            if period not in monthly.index or period - 6 not in monthly.index or period - 12 not in monthly.index:
                continue
            anchor_rows = data.loc[data["date"].dt.to_period("M") == period, "date"]
            if anchor_rows.empty:
                continue
            anchor_date = anchor_rows.max()
            closes = data.loc[data["date"] <= anchor_date, "close"].astype(float)
            log_returns = np.log(closes / closes.shift(1)).dropna().tail(VOLATILITY_DAYS)
            if len(log_returns) < VOLATILITY_DAYS:
                continue
            volatility = float(log_returns.std(ddof=1) * np.sqrt(252))
            if not np.isfinite(volatility) or volatility <= 0:
                continue
            p0, p6, p12 = float(monthly[period]), float(monthly[period-6]), float(monthly[period-12])
            if min(p0, p6, p12) <= 0:
                continue
            r6, r12 = p0 / p6 - 1, p0 / p12 - 1
            monthly_rows.append({
                "Symbol": symbol, "Period": period,
                "A6": r6 / volatility, "A12": r12 / volatility
            })

    raw = pd.DataFrame(monthly_rows)
    if raw.empty:
        return pd.DataFrame()

    ranked_periods = {}
    for period, group in raw.groupby("Period"):
        g = group.copy()
        for source, target in [("A6", "Z6"), ("A12", "Z12")]:
            sd = g[source].std(ddof=0)
            g[target] = 0.0 if not np.isfinite(sd) or sd == 0 else (g[source] - g[source].mean()) / sd
        z = 0.5 * g["Z6"] + 0.5 * g["Z12"]
        g["Score"] = np.where(z >= 0, 1 + z, 1 / (1 - z))
        g = g.sort_values(["Score", "A12"], ascending=False).reset_index(drop=True)
        g["Historical Rank"] = np.arange(1, len(g) + 1)
        ranked_periods[period] = g.set_index("Symbol")[["Historical Rank", "A6"]]

    latest_date = max(pd.Timestamp(d["date"].iloc[-1]) for d in daily_history.values() if not d.empty)
    anchor = latest_date.to_period("M") - 1
    current = ranked_periods.get(anchor)
    one_month = ranked_periods.get(anchor - 1)
    three_month = ranked_periods.get(anchor - 3)
    if current is None or one_month is None or three_month is None:
        return pd.DataFrame()

    rows = []
    live = current_ranked.set_index("Symbol")
    for symbol in current.index:
        if symbol not in live.index or symbol not in one_month.index or symbol not in three_month.index:
            continue
        stock = live.loc[symbol]
        rank_now = int(current.loc[symbol, "Historical Rank"])
        rank_1m = int(one_month.loc[symbol, "Historical Rank"])
        rank_3m = int(three_month.loc[symbol, "Historical Rank"])
        change_1m = rank_1m - rank_now
        change_3m = rank_3m - rank_now
        acceleration_6m = float(current.loc[symbol, "A6"] - one_month.loc[symbol, "A6"])
        close = float(stock["Close"])
        above_50 = close > float(stock["50 DMA"])
        rising_50 = bool(stock["Rising 50 DMA"])
        positive_6m = float(stock["6M Return %"]) > 0
        if rank_now <= TOP_LEADERS or not positive_6m or not above_50 or not rising_50:
            continue
        if change_1m <= 0 and change_3m <= 0 and acceleration_6m <= 0:
            continue
        rows.append({
            "Symbol": symbol, "Current Rank": rank_now,
            "Rank 1M Ago": rank_1m, "Rank 3M Ago": rank_3m,
            "Rank Gain 1M": change_1m, "Rank Gain 3M": change_3m,
            "6M Momentum Acceleration": acceleration_6m,
            "6M Return %": float(stock["6M Return %"]),
            "12M Return %": float(stock["12M Return %"]),
            "Close": close, "50 DMA": float(stock["50 DMA"]),
            "Momentum Score": float(stock["Momentum Score"])
        })

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    # Percentile components are cross-sectional and do not alter the established rank.
    result["Momentum Percentile"] = result["Momentum Score"].rank(pct=True)
    result["1M Rank Percentile"] = result["Rank Gain 1M"].rank(pct=True)
    result["3M Rank Percentile"] = result["Rank Gain 3M"].rank(pct=True)
    result["Acceleration Percentile"] = result["6M Momentum Acceleration"].rank(pct=True)
    result["Emerging Score"] = 100 * (
        0.40 * result["Momentum Percentile"]
        + 0.25 * result["1M Rank Percentile"]
        + 0.20 * result["3M Rank Percentile"]
        + 0.15 * result["Acceleration Percentile"]
    )
    return result.sort_values(
        ["Emerging Score", "Rank Gain 1M", "Rank Gain 3M"],
        ascending=False
    ).head(10).reset_index(drop=True)



def build_position_status(positions, daily_history):
    rows = []
    if positions is None or positions.empty:
        return pd.DataFrame()
    for _, position in positions.iterrows():
        symbol = str(position.get("Symbol", "")).strip().upper()
        try:
            entry = float(position.get("Entry Price", 0))
            quantity = float(position.get("Quantity", 0))
            initial_stop = float(position.get("Initial Stop", 0))
        except (TypeError, ValueError):
            continue
        if not symbol or entry <= 0 or quantity <= 0 or initial_stop <= 0 or initial_stop >= entry:
            continue
        daily = daily_history.get(symbol)
        if daily is None or len(daily) < 20:
            rows.append({"Symbol": symbol, "Action": "DATA NEEDED", "Note": "Run scan with this symbol included"})
            continue
        d = daily.copy().reset_index(drop=True)
        close = float(d["close"].iloc[-1])
        high = d["high"].astype(float) if "high" in d.columns else d["close"].astype(float)
        low = d["low"].astype(float) if "low" in d.columns else d["close"].astype(float)
        previous_close = d["close"].astype(float).shift(1)
        true_range = pd.concat([(high-low), (high-previous_close).abs(), (low-previous_close).abs()], axis=1).max(axis=1)
        atr = float(true_range.tail(14).mean())
        trail_candidate = float(low.tail(10).min() - 0.5 * atr)
        risk_per_share = entry - initial_stop
        r_multiple = (close - entry) / risk_per_share
        booked_value = position.get("50% Booked", False)
        booked = bool(booked_value) if pd.notna(booked_value) else False
        prior_trailing = position.get("Trailing Stop", np.nan)
        try:
            prior_trailing = float(prior_trailing) if pd.notna(prior_trailing) else initial_stop
        except (TypeError, ValueError):
            prior_trailing = initial_stop
        # Saved stop can only stay flat or rise; it is never loosened.
        active_stop = max(initial_stop, prior_trailing, trail_candidate) if booked else max(initial_stop, prior_trailing)
        ma20 = float(d["close"].astype(float).tail(20).mean())
        ma50 = float(d["close"].astype(float).tail(50).mean()) if len(d) >= 50 else np.nan
        if close <= active_stop:
            action = "EXIT"
            note = "Completed close at/below active stop"
        elif not booked and r_multiple >= 2:
            action = "BOOK 50%"
            note = "2R reached; book half, then activate trailing stop"
        elif booked and close < ma20:
            action = "TRAIL / CAUTION"
            note = "Below 20 DMA; protect remaining position"
        elif np.isfinite(ma50) and close < ma50:
            action = "TRAIL / CAUTION"
            note = "Below 50 DMA; review trend deterioration"
        else:
            action = "HOLD"
            note = "Trend intact; keep monitoring active stop"
        rows.append({
            "Symbol": symbol, "Close": close, "Qty": quantity,
            "P/L %": (close / entry - 1) * 100, "R Multiple": r_multiple,
            "50% Booked": booked, "Trailing Stop": active_stop, "Active Stop": active_stop,
            "10D Low - 0.5 ATR": trail_candidate,
            "20 DMA": ma20, "50 DMA": ma50, "Action": action, "Note": note
        })
    return pd.DataFrame(rows)


def fmt_pct(value):
    return f"{value:+.1f}%"


def show_table(df):
    if df.empty:
        st.info("No stocks in this group on the latest scan.")
        return

    view = df.copy()
    for col in ["Close", "20 DMA", "50 DMA", "200 DMA"]:
        view[col] = view[col].map(lambda x: f"₹{x:,.2f}")
    for col in ["6M Return %", "12M Return %", "Annual Volatility %"]:
        view[col] = view[col].map(fmt_pct)
    if "Supertrend 10,2" in view.columns:
        view["Supertrend 10,2"] = view["Supertrend 10,2"].map(lambda x: f"₹{x:,.2f}")
    if "RSI 14" in view.columns:
        view["RSI 14"] = view["RSI 14"].map(lambda x: f"{x:.1f}")
    view["Momentum Score"] = view["Momentum Score"].map(lambda x: f"{x:.2f}")
    view["Rank"] = view["Rank"].astype(int)

    columns = [
        "Rank", "Symbol", "Status", "Trend Status", "Close", "6M Return %",
        "12M Return %", "Momentum Score", "RSI 14", "Runner Trend",
        "Supertrend 10,2", "20 DMA", "50 DMA", "200 DMA",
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
        daily_history = {}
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
            ranked_universe_symbols = set(s for s in symbols if s in fno_symbols)
            eligible_symbols = list(ranked_universe_symbols)
            held = st.session_state.get("tracked_positions", pd.DataFrame())
            held_symbols = []
            if held is not None and not held.empty and "Symbol" in held.columns:
                held_symbols = [
                    str(value).strip().upper()
                    for value in held["Symbol"].dropna().tolist()
                    if str(value).strip()
                ]
            eligible_symbols = list(dict.fromkeys(eligible_symbols + held_symbols))
        except Exception as exc:
            st.error(f"Could not verify NSE F&O eligibility. Scan stopped rather than using an incomplete universe: {exc}")
            eligible_symbols = []

        if not eligible_symbols:
            st.error("No eligible Nifty 200 F&O underlyings were found. Check Zerodha's NFO instrument master.")
        else:
            st.info(f"Scanning {len(eligible_symbols)} symbols: current Nifty 200 F&O candidates plus manually tracked holdings. Held stocks remain monitored even if they leave the scanner universe.")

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
                        daily_history[symbol] = daily.copy()
                        if symbol in ranked_universe_symbols:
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
        emerging = build_emerging_leaders(daily_history, ranked)
        st.session_state["momentum_daily_history"] = daily_history
        st.session_state["emerging_leaders"] = emerging
        st.session_state["momentum_results"] = ranked
        st.session_state["momentum_errors"] = pd.DataFrame(errors)
        st.session_state["momentum_scan_time"] = datetime.now(IST).strftime(
            "%d-%b-%Y %I:%M %p"
        )
        status.success("Momentum scan completed.")

if "momentum_results" in st.session_state:
    df = st.session_state["momentum_results"]
    errors = st.session_state.get("momentum_errors", pd.DataFrame())
    emerging = st.session_state.get("emerging_leaders", pd.DataFrame())

    st.divider()
    st.subheader("Latest momentum monitor")
    st.caption(f"Last scan: {st.session_state.get('momentum_scan_time', 'N/A')}")

    ready = df[df["Status"] == "READY TO BUY"].head(3).copy() if not df.empty else pd.DataFrame()
    near = df[df["Status"] == "NEAR BUY"].head(3).copy() if not df.empty else pd.DataFrame()
    strongest = df[df["Status"] == "STRONGEST MOMENTUM"].head(3).copy() if not df.empty else pd.DataFrame()
    weakening = df[df["Status"] == "TREND WEAKENING"].head(3).copy() if not df.empty else pd.DataFrame()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ready to buy", len(ready))
    c2.metric("Near buy", len(near))
    c3.metric("Strong momentum", len(strongest))
    c4.metric("Trend weakening", len(weakening))

    ready_tab, near_tab, strong_tab, weak_tab, emerging_tab = st.tabs(
        ["READY TO BUY", "NEAR BUY", "STRONGEST MOMENTUM", "TREND WEAKENING", "RISING LEADERS"]
    )
    with ready_tab:
        st.caption("Top 3 ranked stocks with a 20-session breakout close and volume at least 1.5x the prior 20-session average.")
        show_table(ready)
    with near_tab:
        st.caption("Top 3 ranked stocks approaching a 20-session breakout level or a bullish candle near the 20 DMA.")
        show_table(near)
    with strong_tab:
        st.caption("Top 3 remaining stocks in the top-30 momentum group with positive 6M/12M returns and a healthy rising trend. RSI is informational only; ABOVE SUPERTREND is a trend-strength reference for monitoring a potential runner, not an automatic exit rule.")
        show_table(strongest)
    with weak_tab:
        st.caption("Up to 3 highest-ranked stocks with a weakening or broken trend structure. Review alerts; these are not automatic sell instructions.")
        show_table(weakening)

    with emerging_tab:
        st.caption("Experimental watchlist: up to 10 stocks outside the top 30 with positive 6M returns, price above a rising 50 DMA, and improving cross-sectional momentum/rank. Not BUY signals; ranking history uses completed month-end data.")
        if emerging.empty:
            st.info("No emerging leaders met the current conditions on this scan.")
        else:
            view = emerging.copy()
            for col in ["Close", "50 DMA"]:
                view[col] = view[col].map(lambda x: f"₹{x:,.2f}")
            for col in ["6M Return %", "12M Return %"]:
                view[col] = view[col].map(fmt_pct)
            view["Emerging Score"] = view["Emerging Score"].map(lambda x: f"{x:.1f}")
            st.dataframe(view[["Symbol", "Emerging Score", "Current Rank", "Rank 1M Ago", "Rank 3M Ago", "Rank Gain 1M", "Rank Gain 3M", "6M Return %", "12M Return %", "Close", "50 DMA"]], use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Position Tracker — HOLD / BOOK 50% / TRAIL / EXIT")
    st.caption("Add positions manually. The tracker uses completed daily candles only. Initial stop is entered by you; after you mark 50% booked, the trailing stop ratchets upward to the higher of the initial stop and 10-day low minus 0.5 ATR. No orders are placed.")
    if "tracked_positions" not in st.session_state:
        st.session_state["tracked_positions"] = pd.DataFrame(columns=["Symbol", "Entry Price", "Quantity", "Initial Stop", "50% Booked", "Trailing Stop"])
    uploaded_positions = st.file_uploader("Load saved positions CSV", type=["csv"], key="position_csv_upload")
    if uploaded_positions is not None:
        try:
            loaded = pd.read_csv(uploaded_positions)
            required = ["Symbol", "Entry Price", "Quantity", "Initial Stop", "50% Booked"]
            if all(column in loaded.columns for column in required):
                if "Trailing Stop" not in loaded.columns:
                    loaded["Trailing Stop"] = loaded["Initial Stop"]
                st.session_state["tracked_positions"] = loaded[required + ["Trailing Stop"]].copy()
                st.success("Positions loaded. Review the table and save an updated CSV after changes.")
            else:
                st.error("CSV needs columns: " + ", ".join(required))
        except Exception as exc:
            st.error(f"Could not read positions CSV: {exc}")
    edited_positions = st.data_editor(
        st.session_state["tracked_positions"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="position_editor",
        column_config={
            "Symbol": st.column_config.TextColumn("Symbol"),
            "Entry Price": st.column_config.NumberColumn("Entry Price", min_value=0.0, format="%.2f"),
            "Quantity": st.column_config.NumberColumn("Quantity", min_value=0.0),
            "Initial Stop": st.column_config.NumberColumn("Initial Stop", min_value=0.0, format="%.2f"),
            "50% Booked": st.column_config.CheckboxColumn("50% Booked"),
            "Trailing Stop": st.column_config.NumberColumn("Trailing Stop (saved)", min_value=0.0, format="%.2f")
        }
    )
    st.session_state["tracked_positions"] = edited_positions
    if st.button("Refresh position actions", use_container_width=True):
        st.session_state["position_refresh"] = datetime.now(IST).isoformat()
    position_status = build_position_status(
        st.session_state["tracked_positions"],
        st.session_state.get("momentum_daily_history", {})
    )
    if not position_status.empty and "Trailing Stop" in position_status.columns:
        stop_map = position_status.dropna(subset=["Trailing Stop"]).set_index("Symbol")["Trailing Stop"].to_dict()
        if "Trailing Stop" not in st.session_state["tracked_positions"].columns:
            st.session_state["tracked_positions"]["Trailing Stop"] = np.nan
        for row_index, row in st.session_state["tracked_positions"].iterrows():
            symbol_key = str(row.get("Symbol", "")).strip().upper()
            if symbol_key in stop_map:
                old_stop = row.get("Trailing Stop", np.nan)
                try:
                    old_stop = float(old_stop) if pd.notna(old_stop) else 0.0
                except (TypeError, ValueError):
                    old_stop = 0.0
                st.session_state["tracked_positions"].at[row_index, "Trailing Stop"] = max(old_stop, float(stop_map[symbol_key]))
    if position_status.empty:
        st.info("Add a position above. After a scan, the tracker will calculate its current action and stop.")
    else:
        st.dataframe(position_status, use_container_width=True, hide_index=True)
        if "Action" in position_status.columns:
            exits = position_status[position_status["Action"] == "EXIT"]["Symbol"].tolist()
            bookings = position_status[position_status["Action"] == "BOOK 50%"]["Symbol"].tolist()
            if exits:
                st.error("EXIT alert: " + ", ".join(exits))
            if bookings:
                st.warning("BOOK 50% alert: " + ", ".join(bookings))
    st.download_button(
        "Download positions CSV (includes saved trailing stops)",
        data=st.session_state["tracked_positions"].to_csv(index=False).encode("utf-8"),
        file_name="momentum_positions.csv",
        mime="text/csv"
    )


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
