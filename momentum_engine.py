"""Canonical Momentum Monitor calculations shared by Scan All and its standalone page."""
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from supertrend import calculate_supertrend

IST = ZoneInfo("Asia/Kolkata")
COMPLETED_CANDLE_CUTOFF = "15:45"
LOOKBACK_6M_MONTHS = 6
LOOKBACK_12M_MONTHS = 12
VOLATILITY_DAYS = 252
TOP_LEADERS = 30
MAX_ENTRY_EXTENSION_PCT = 10.0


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


def calculate_stock_metrics(symbol, daily, review_date=None):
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
    review_date = pd.Timestamp(review_date if review_date is not None else datetime.now(IST).date())
    anchor_period = review_date.to_period("M") - 1
    if latest_daily_date.to_period("M") < anchor_period:
        return None, f"Missing data for review month {anchor_period}"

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
        "Momentum Price Date": anchor_date.date(),
        "1M Return %": (price_ref / float(monthly_periods.loc[anchor_period - 1]) - 1) * 100,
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
    # All stocks must use the same latest observed session in the review month.
    # A stale symbol must not be ranked against fresher peers.
    if "Momentum Price Date" in df:
        common_date = df["Momentum Price Date"].max()
        df = df[df["Momentum Price Date"] == common_date].copy()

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

    # Monthly selection: take up to two highest-ranked established leaders.
    # Breakout is not mandatory; this is a multi-week/month momentum strategy.
    # The 10% 20-DMA extension is a soft entry guard, not a sell signal.
    eligible = df[
        (df["Rank"] <= TOP_LEADERS)
        & df["Absolute Strength"]
        & df["Trend Confirmed"]
    ].copy()
    buy_idx = eligible[
        eligible["20 EMA Distance %"] <= MAX_ENTRY_EXTENSION_PCT
    ].head(2).index
    df.loc[buy_idx, "Status"] = "BUY"

    remaining = eligible.drop(index=buy_idx)
    leader_idx = remaining.head(TOP_LEADERS).index
    df.loc[leader_idx, "Status"] = "RISING LEADER"
    return df
