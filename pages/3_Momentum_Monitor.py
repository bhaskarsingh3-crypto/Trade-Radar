import io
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
MAX_ENTRY_EXTENSION_PCT = 10.0  # display-only extension warning; not a BUY filter


st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon="🚀",
    layout="wide"
)

apply_dashboard_theme()

st.title("🚀 Momentum Monitor")
st.caption("Nifty 200 · Relative and absolute strength · Designed to track sustained leaders")

with st.expander("About this scanner and its limitations", expanded=False):
    st.write("Monitoring only — no automatic orders or guaranteed BUY signals. Each weekly review selects up to two of the strongest qualified momentum leaders. Existing holdings are reviewed for trend deterioration. The ranking uses a Nifty 200 F&O universe and is not an official NSE index replication. Distance above the daily 20 EMA is shown as an entry-extension warning, not a hard BUY filter. A completed daily close below the 200 DMA is the SELL trigger; 50 DMA weakness is REVIEW only.")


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

    ema20 = float(close.ewm(span=20, adjust=False, min_periods=20).mean().iloc[-1])
    ma50 = float(close.tail(50).mean())
    ma150 = float(close.tail(150).mean())
    ma200 = float(close.tail(200).mean())
    latest = float(close.iloc[-1])
    previous_50_dma = float(close.iloc[-51:-1].mean()) if len(close) >= 51 else np.nan
    ma50_20_sessions_ago = float(close.iloc[-70:-20].mean()) if len(close) >= 70 else np.nan
    ma200_20_sessions_ago = float(close.iloc[-220:-20].mean()) if len(close) >= 220 else np.nan
    below_50_two_closes = bool(
        len(close) >= 51 and close.iloc[-1] < ma50
        and close.iloc[-2] < previous_50_dma
    )
    rising_50_dma = bool(np.isfinite(ma50_20_sessions_ago) and ma50 > ma50_20_sessions_ago)
    rising_200_dma = bool(
        np.isfinite(ma200_20_sessions_ago) and ma200 > ma200_20_sessions_ago
    )
    # Established trend template: price > 50 DMA > 150 DMA > 200 DMA,
    # with the 200 DMA rising over approximately one trading month.
    trend_ok = latest > ma50 > ma150 > ma200 and rising_50_dma and rising_200_dma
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
    raw_supertrend = st_data["Supertrend"].iloc[-1]
    raw_st_bullish = st_data["ST_Bullish"].iloc[-1]
    supertrend_value = (
        float(raw_supertrend) if pd.notna(raw_supertrend) else np.nan
    )
    if pd.notna(raw_supertrend) and pd.notna(raw_st_bullish):
        supertrend_bullish = bool(raw_st_bullish)
        runner_trend = (
            "ABOVE SUPERTREND"
            if supertrend_bullish and latest >= supertrend_value
            else "BELOW SUPERTREND"
        )
    else:
        runner_trend = "SUPERTREND UNAVAILABLE"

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
    near_20dma = bool(ema20 > 0 and abs(latest / ema20 - 1) <= 0.03)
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
        "20 EMA": ema20,
        "50 DMA": ma50,
        "150 DMA": ma150,
        "200 DMA": ma200,
        "20 EMA Distance %": (latest / ema20 - 1.0) * 100 if ema20 > 0 else np.nan,
        "200 DMA Rising": rising_200_dma,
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

    df["Trend Status"] = np.where(df["Trend Confirmed"], "HEALTHY", "NOT QUALIFIED")
    df["Status"] = "NOT DISPLAYED"
    df["Entry Risk"] = np.where(
        df["20 EMA Distance %"] > MAX_ENTRY_EXTENSION_PCT,
        "EXTENDED - WAIT",
        "NORMAL"
    )

    # Weekly selection: take up to two highest-ranked established leaders.
    # Breakout is not mandatory; this is a multi-week/month momentum strategy.
    # EMA20 extension is an entry-risk warning only; it does not remove a qualified leader from BUY.
    eligible = df[
        (df["Rank"] <= TOP_LEADERS)
        & df["Absolute Strength"]
        & df["Trend Confirmed"]
    ].copy()
    # EMA20 extension is displayed as a caution, not used to exclude a leader.
    buy_idx = eligible.head(2).index
    df.loc[buy_idx, "Status"] = "BUY"

    remaining = eligible.drop(index=buy_idx)
    leader_idx = remaining.head(TOP_LEADERS).index
    df.loc[leader_idx, "Status"] = "RISING LEADER"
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



def build_momentum_holding_status(holdings, daily_history, ranked):
    """Weekly HOLD / REVIEW / SELL assessment for manually tracked momentum holdings."""
    rows = []
    if holdings is None or holdings.empty:
        return pd.DataFrame()

    rank_map = {}
    metrics_map = {}
    if isinstance(ranked, pd.DataFrame) and not ranked.empty:
        rank_map = ranked.set_index("Symbol")["Rank"].to_dict()
        metrics_map = ranked.set_index("Symbol").to_dict("index")

    for _, holding in holdings.iterrows():
        symbol = str(holding.get("Symbol", "")).strip().upper()
        if not symbol:
            continue

        daily = daily_history.get(symbol)
        if daily is None or len(daily) < 220:
            rows.append({
                "Symbol": symbol, "Current Rank": rank_map.get(symbol, np.nan),
                "Action": "DATA NEEDED",
                "Reason": "Run a scan with this holding included; 220 sessions are needed."
            })
            continue

        close_series = daily["close"].astype(float).reset_index(drop=True)
        close = float(close_series.iloc[-1])
        ma50 = float(close_series.tail(50).mean())
        ma200 = float(close_series.tail(200).mean())
        ma50_20_sessions_ago = float(close_series.iloc[-70:-20].mean())
        rising_50 = ma50 > ma50_20_sessions_ago
        previous_50 = float(close_series.iloc[-51:-1].mean())
        below_50_twice = bool(
            close < ma50 and float(close_series.iloc[-2]) < previous_50
        )
        current_rank = rank_map.get(symbol, np.nan)
        current_metrics = metrics_map.get(symbol, {})
        previous_rank = pd.to_numeric(
            pd.Series([holding.get("Previous Rank", np.nan)]), errors="coerce"
        ).iloc[0]
        previous_score = pd.to_numeric(
            pd.Series([holding.get("Previous Momentum Score", np.nan)]), errors="coerce"
        ).iloc[0]
        current_score = current_metrics.get("Momentum Score", np.nan)
        rank_change = previous_rank - current_rank if pd.notna(previous_rank) and pd.notna(current_rank) else np.nan
        score_change = current_score - previous_score if pd.notna(previous_score) and pd.notna(current_score) else np.nan

        # Do not sell on RSI or one weak candle. Require structural deterioration.
        if close < ma200:
            action = "SELL"
            reason = "Completed daily close below the 200 DMA: long-term trend breakdown."
        elif below_50_twice:
            action = "REVIEW"
            reason = "Two closes below the 50 DMA: monitor closely; SELL only on a completed close below the 200 DMA."
        elif not np.isfinite(current_rank) or current_rank > TOP_LEADERS:
            action = "REVIEW"
            reason = "No longer in the top-30 momentum leadership group; check next weekly review."
        else:
            action = "HOLD"
            reason = "Long-term trend remains intact; continue riding the momentum."

        entry_price = pd.to_numeric(
            pd.Series([holding.get("Entry Price", np.nan)]), errors="coerce"
        ).iloc[0]
        pnl_pct = (
            (close / float(entry_price) - 1.0) * 100
            if pd.notna(entry_price) and float(entry_price) > 0 else np.nan
        )
        rows.append({
            "Symbol": symbol,
            "Entry Price": entry_price,
            "Close": close,
            "P/L %": pnl_pct,
            "Current Rank": current_rank,
            "Previous Rank": previous_rank,
            "Rank Change": rank_change,
            "Momentum Score": current_score,
            "Previous Momentum Score": previous_score,
            "Score Change": score_change,
            "6M Return %": current_metrics.get("6M Return %", np.nan),
            "12M Return %": current_metrics.get("12M Return %", np.nan),
            "20 EMA Distance %": current_metrics.get("20 EMA Distance %", np.nan),
            "RSI 14": current_metrics.get("RSI 14", np.nan),
            "Runner Trend": current_metrics.get("Runner Trend", "UNAVAILABLE"),
            "50 DMA": ma50,
            "200 DMA": ma200,
            "50 DMA Rising": rising_50,
            "Action": action,
            "Reason": reason
        })
    return pd.DataFrame(rows)


def fmt_pct(value):
    return f"{value:+.1f}%"


def show_table(df):
    if df.empty:
        st.info("No stocks in this group on the latest scan.")
        return

    view = df.copy()
    for col in ["Close", "20 EMA", "50 DMA", "150 DMA", "200 DMA"]:
        view[col] = view[col].map(lambda x: f"₹{x:,.2f}")
    if "20 EMA Distance %" in view.columns:
        view["20 EMA Distance %"] = view["20 EMA Distance %"].map(fmt_pct)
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
        "12M Return %", "Momentum Score", "20 EMA Distance %", "Entry Risk", "RSI 14", "Runner Trend",
        "Supertrend 10,2", "20 EMA", "50 DMA", "150 DMA", "200 DMA",
        "200 DMA Rising", "Momentum As Of", "Latest Date"
    ]
    st.dataframe(
        view[[c for c in columns if c in view.columns]],
        use_container_width=True,
        hide_index=True
    )


def make_momentum_excel_export(buy, leaders, holdings, scan_time):
    """Create a multi-sheet Excel workbook from the weekly momentum review."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame({"Last Review": [scan_time]}).to_excel(
            writer, sheet_name="Review Info", index=False
        )
        for sheet_name, frame in [
            ("Weekly BUY", buy), ("Rising Leaders", leaders), ("Holdings", holdings)
        ]:
            frame.to_excel(writer, sheet_name=sheet_name, index=False)
    output.seek(0)
    return output.getvalue()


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
    "The weekly review selects up to two leaders from the top-30 qualified momentum cohort; it is not an official index reconstitution or weight calculation."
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
            held = st.session_state.get("momentum_holdings", pd.DataFrame())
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
        st.session_state["momentum_daily_history"] = daily_history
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

    buy = df[df["Status"] == "BUY"].head(2).copy() if not df.empty else pd.DataFrame()
    leaders = df[df["Status"] == "RISING LEADER"].head(TOP_LEADERS).copy() if not df.empty else pd.DataFrame()

    c1, c2 = st.columns(2)
    c1.metric("Weekly BUY candidates", len(buy))
    c2.metric("Other qualified leaders", len(leaders))

    buy_tab, leaders_tab = st.tabs(["WEEKLY BUY", "RISING LEADERS"])
    with buy_tab:
        st.caption("Up to two highest-ranked qualified leaders. Breakout is not compulsory. EMA20 distance is shown as an extension warning, not a hard BUY filter.")
        show_table(buy)
    with leaders_tab:
        st.caption("Other top-30 stocks with positive 6M/12M momentum and a confirmed rising trend. These remain on watch for future weekly reviews.")
        show_table(leaders)

    excel_data = make_momentum_excel_export(
        buy, leaders, pd.DataFrame(), st.session_state.get("momentum_scan_time", "N/A")
    )
    st.download_button(
        "Download Momentum Scan Excel",
        data=excel_data,
        file_name="momentum_monitor.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )

    st.divider()
    st.divider()
    st.subheader("Momentum Holdings — HOLD / REVIEW / SELL")
    st.caption("Add the stocks you actually own. The list is saved between sessions by downloading the CSV and uploading it at your next review. Exit alerts are based on completed daily closes; this tracker does not place orders.")
    if "momentum_holdings" not in st.session_state:
        st.session_state["momentum_holdings"] = pd.DataFrame(
            columns=["Symbol", "Added Date", "Entry Price", "Previous Rank", "Previous Momentum Score"]
        )

    uploaded_holdings = st.file_uploader(
        "Load saved momentum holdings CSV", type=["csv"], key="momentum_holdings_csv_upload"
    )
    if uploaded_holdings is not None:
        try:
            loaded = pd.read_csv(uploaded_holdings)
            required = ["Symbol"]
            if not all(column in loaded.columns for column in required):
                st.error("CSV must contain a Symbol column.")
            else:
                if "Added Date" not in loaded.columns:
                    loaded["Added Date"] = ""
                if "Entry Price" not in loaded.columns:
                    loaded["Entry Price"] = np.nan
                if "Previous Rank" not in loaded.columns:
                    loaded["Previous Rank"] = np.nan
                if "Previous Momentum Score" not in loaded.columns:
                    loaded["Previous Momentum Score"] = np.nan
                st.session_state["momentum_holdings"] = loaded[
                    ["Symbol", "Added Date", "Entry Price", "Previous Rank", "Previous Momentum Score"]
                ].copy()
                st.success("Momentum holdings loaded.")
        except Exception as exc:
            st.error(f"Could not read holdings CSV: {exc}")

    edited_holdings = st.data_editor(
        st.session_state["momentum_holdings"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="momentum_holdings_editor",
        column_config={
            "Symbol": st.column_config.TextColumn("Symbol"),
            "Added Date": st.column_config.TextColumn("Added Date (YYYY-MM-DD)"),
            "Entry Price": st.column_config.NumberColumn("Entry Price (optional)", min_value=0.0, format="%.2f"),
            "Previous Rank": st.column_config.NumberColumn("Previous Rank (auto snapshot)", disabled=True),
            "Previous Momentum Score": st.column_config.NumberColumn("Previous Score (auto snapshot)", format="%.3f", disabled=True)
        }
    )
    st.session_state["momentum_holdings"] = edited_holdings
    holding_status = build_momentum_holding_status(
        st.session_state["momentum_holdings"],
        st.session_state.get("momentum_daily_history", {}),
        st.session_state.get("momentum_results", pd.DataFrame())
    )
    if holding_status.empty:
        st.info("Add your current momentum holdings above. Their HOLD / REVIEW / SELL status will appear after the next scan.")
    else:
        st.dataframe(holding_status, use_container_width=True, hide_index=True)
        sells = holding_status[holding_status["Action"] == "SELL"]["Symbol"].tolist()
        reviews = holding_status[holding_status["Action"] == "REVIEW"]["Symbol"].tolist()
        if sells:
            st.error("SELL — confirmed trend deterioration: " + ", ".join(sells))
        if reviews:
            st.warning("REVIEW — momentum leadership or trend is weakening: " + ", ".join(reviews))

    snapshot_holdings = st.session_state["momentum_holdings"].copy()
    current_rank_map = (
        st.session_state["momentum_results"].set_index("Symbol")["Rank"].to_dict()
        if not st.session_state["momentum_results"].empty else {}
    )
    current_score_map = (
        st.session_state["momentum_results"].set_index("Symbol")["Momentum Score"].to_dict()
        if not st.session_state["momentum_results"].empty else {}
    )
    # Save the current scan as the baseline for the next weekly comparison.
    snapshot_holdings["Previous Rank"] = snapshot_holdings["Symbol"].map(current_rank_map).combine_first(snapshot_holdings["Previous Rank"])
    snapshot_holdings["Previous Momentum Score"] = snapshot_holdings["Symbol"].map(current_score_map).combine_first(snapshot_holdings["Previous Momentum Score"])

    st.download_button(
        "Download updated holdings CSV (save for next week)",
        data=snapshot_holdings.to_csv(index=False).encode("utf-8"),
        file_name="momentum_holdings.csv",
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
