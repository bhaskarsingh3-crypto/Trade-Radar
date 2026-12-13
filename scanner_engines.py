"""Pure scanner calculations reusable by individual pages and the combined scan."""
import numpy as np
import pandas as pd
from datetime import datetime
from zoneinfo import ZoneInfo

from zerodha_data import get_historical_data
from instruments import get_instrument_token
from strategy import calculate_indicators, convert_daily_to_weekly, convert_daily_to_monthly
from multi_year import calculate_multi_year_levels, confirm_weekly_breakout, assess_daily_entry, convert_daily_to_completed_weekly
from supertrend import calculate_supertrend
from target_engine import calculate_targets
from flat_base_quality_engine import detect_flat_base_quality

IST = ZoneInfo("Asia/Kolkata")
COMPLETED_CANDLE_CUTOFF = "15:45"
HISTORY_DAYS = 1900
LOOKBACK_6M_MONTHS = 6
LOOKBACK_12M_MONTHS = 12
VOLATILITY_DAYS = 252
TOP_LEADERS = 30

def get_resistance(daily_df, weekly_df, entry_trigger):
    candidates = []

    recent_daily = daily_df.tail(120).reset_index(drop=True)

    for j in range(2, len(recent_daily) - 2):
        high_value = float(recent_daily.iloc[j]["high"])
        nearby = recent_daily["high"].iloc[j - 2:j + 3]

        if high_value >= float(nearby.max()) and high_value > entry_trigger:
            candidates.append(high_value)

    recent_weekly = weekly_df.tail(52).reset_index(drop=True)

    for j in range(1, len(recent_weekly) - 1):
        high_value = float(recent_weekly.iloc[j]["high"])
        nearby = recent_weekly["high"].iloc[j - 1:j + 2]

        if high_value >= float(nearby.max()) and high_value > entry_trigger:
            candidates.append(high_value)

    if not candidates:
        return None, None, "NO RESISTANCE DETECTED"

    resistance = min(candidates)
    upside = round(
        ((resistance - entry_trigger) / entry_trigger) * 100, 2
    )

    if upside >= 8:
        status = "EXCELLENT ROOM"
    elif upside >= 5:
        status = "GOOD ROOM"
    elif upside >= 3:
        status = "LIMITED ROOM"
    else:
        status = "VERY LIMITED ROOM"

    return round(resistance, 2), upside, status


def get_recent_breakout(daily_df, lookback=3):
    """
    Find a close above a confirmed prior swing-high resistance.
    Only completed daily candles are passed into this function.
    """
    data = daily_df.reset_index(drop=True).copy()

    if len(data) < 10:
        return None, None, None, "NO RECENT BREAKOUT"

    latest_close = float(data.iloc[-1]["close"])
    first_check = max(5, len(data) - lookback)
    confirmed = []

    for breakout_idx in range(first_check, len(data)):
        breakout_close = float(data.iloc[breakout_idx]["close"])
        previous_close = float(data.iloc[breakout_idx - 1]["close"])
        candidates = []

        # A pivot must have two candles on its right before the breakout.
        for j in range(2, breakout_idx - 2):
            resistance_level = float(data.iloc[j]["high"])
            nearby_highs = data["high"].iloc[j - 2:j + 3]

            is_pivot_high = resistance_level >= float(nearby_highs.max())
            crossed_resistance = (
                previous_close <= resistance_level
                and breakout_close > resistance_level
            )

            if is_pivot_high and crossed_resistance:
                candidates.append(resistance_level)

        if candidates:
            confirmed.append({
                "level": max(candidates),
                "index": breakout_idx
            })

    if not confirmed:
        return None, None, None, "NO RECENT BREAKOUT"

    latest_breakout = confirmed[-1]
    breakout_level = round(float(latest_breakout["level"]), 2)
    breakout_age = len(data) - 1 - latest_breakout["index"]
    breakout_date = data.iloc[latest_breakout["index"]]["date"]

    if latest_close <= breakout_level:
        return (
            breakout_level,
            breakout_date,
            breakout_age,
            "BREAKOUT NOT HOLDING"
        )

    return (
        breakout_level,
        breakout_date,
        breakout_age,
        "CONFIRMED BREAKOUT"
    )


def keep_completed_daily_candles(daily):
    """
    Exclude today's candle before market data is expected
    to be complete. Include it after 3:45 PM IST if available.
    """
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    today = now.date()

    after_market_close = (
        now.hour > 15
        or (now.hour == 15 and now.minute >= 45)
    )

    if after_market_close:
        daily = daily[
            daily["date"].dt.date <= today
        ].copy()
    else:
        daily = daily[
            daily["date"].dt.date < today
        ].copy()

    return daily


def scan_trade_radar_stock(kite, symbol, candles=None, token=None):
    if token is None:
        token = get_instrument_token(kite, symbol)

    if not token:
        raise ValueError("Instrument token not found")

    if candles is None:
        candles = get_historical_data(
            kite, token, interval="day", days=400
        )

    daily = pd.DataFrame(candles)

    if daily.empty:
        raise ValueError("No daily data received")

    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date").reset_index(drop=True)
    daily = keep_completed_daily_candles(daily)

    if len(daily) < 100:
        raise ValueError("Insufficient daily history")

    daily = calculate_indicators(daily)
    daily = calculate_supertrend(daily, 10, 2)

    weekly = convert_daily_to_weekly(daily)
    weekly = calculate_indicators(weekly)
    weekly = calculate_supertrend(weekly, 10, 2)

    if len(weekly) < 30:
        raise ValueError("Insufficient weekly history")

    latest = daily.iloc[-1]
    previous = daily.iloc[-2]
    five_days_ago = daily.iloc[-6]
    w = weekly.iloc[-1]

    price = float(latest["close"])
    ema20 = float(latest["EMA20"])
    ema50 = float(latest["EMA50"])

    weekly_ema20 = float(w["EMA20"])
    weekly_ema50 = float(w["EMA50"])
    weekly_rsi = float(w["RSI"])

    weekly_st = bool(w["ST_Bullish"])
    daily_st = bool(latest["ST_Bullish"])

    weekly_pass = (
        weekly_ema20 > weekly_ema50
        and weekly_st
        and weekly_rsi > 50
    )

    weekly_failure_reasons = []

    if weekly_ema20 <= weekly_ema50:
        weekly_failure_reasons.append("EMA20 BELOW EMA50")

    if not weekly_st:
        weekly_failure_reasons.append("WEEKLY SUPERTREND BEARISH")

    if weekly_rsi <= 50:
        weekly_failure_reasons.append("WEEKLY RSI BELOW 50")

    weekly_failure_reason = (
        "PASS" if not weekly_failure_reasons
        else "; ".join(weekly_failure_reasons)
    )

    near_qualifier = (
        weekly_ema20 > weekly_ema50
        and weekly_st
        and 45 <= weekly_rsi <= 50
    )

    daily_trend = ema20 > ema50
    price_above_ema20 = price > ema20

    # EMA20 pullback detection
    ema20_distance_pct = ((price - ema20) / ema20) * 100

    ema20_approach = (
        -1.5 <= ema20_distance_pct <= 2
    )

    # Check whether price tested EMA20 in the last 5 sessions
    recent_ema20_test = (
        daily["low"].tail(5) <= daily["EMA20"].tail(5) * 1.01
    ).any()

    pullback_support_test = (
        recent_ema20_test
        and -3 <= ema20_distance_pct <= 6
    )

    # Check for a bullish recovery candle
    pullback_recovery = (
        pullback_support_test
        and price > ema20
        and float(latest["close"]) > float(latest["open"])
        and float(latest["close"]) > float(previous["close"])
    )

    distance = ((price - ema20) / ema20) * 100
    atr = float(latest["ATR"])

    if np.isfinite(atr) and atr > 0:
        distance_atr = (price - ema20) / atr
    else:
        distance_atr = np.nan

    if distance <= 0:
        extension_status = "BELOW EMA20"
    elif distance >= 7 or (
        np.isfinite(distance_atr) and distance_atr >= 3
    ):
        extension_status = "EXTREME EXTENSION"
    elif distance >= 5 or (
        np.isfinite(distance_atr) and distance_atr >= 2
    ):
        extension_status = "EXTENDED"
    elif distance >= 3 or (
        np.isfinite(distance_atr) and distance_atr >= 1.5
    ):
        extension_status = "SLIGHTLY EXTENDED"
    else:
        extension_status = "NORMAL"

    ema50_rising = (
        float(latest["EMA50"]) > float(five_days_ago["EMA50"])
    )

    k = float(latest["Stoch_K"])
    d = float(latest["Stoch_D"])
    prev_k = float(previous["Stoch_K"])
    prev_d = float(previous["Stoch_D"])

    stoch_cross = prev_k <= prev_d and k > d
    stoch_strong = stoch_cross and k < 80

    stoch_positive = (
        k > d and k > prev_k and d > prev_d
    )

    stoch_recovering = k < d and k > prev_k
    stoch_overbought = k >= 80

    if stoch_strong:
        momentum = "STRONG MOMENTUM"
    elif stoch_positive:
        momentum = "POSITIVE MOMENTUM"
    elif stoch_recovering:
        momentum = "RECOVERING"
    else:
        momentum = "WEAK MOMENTUM"

    volume_ok = (
        float(latest["volume"]) > float(latest["Volume_Avg20"])
    )

    # Final EMA20 pullback confirmation
    pullback_confirmed = (
        pullback_recovery
        and volume_ok
        and daily_trend
    )

    # EMA20 pullback status
    if pullback_confirmed:
        pullback_status = "RECOVERY CONFIRMED"
    elif pullback_support_test:
        pullback_status = "SUPPORT TESTED - WAIT"
    elif ema20_approach:
        pullback_status = "EMA20 APPROACH"
    else:
        pullback_status = "NO PULLBACK SETUP"

    # Recent breakout check uses completed daily candles only.
    (
        breakout_level,
        breakout_date,
        breakout_age,
        breakout_status
    ) = get_recent_breakout(daily, lookback=3)

    breakout_gap = None
    breakout_extended = False
    breakout_not_holding = breakout_status == "BREAKOUT NOT HOLDING"

    if breakout_status == "CONFIRMED BREAKOUT":
        breakout_gap = round(
            ((price - breakout_level) / breakout_level) * 100, 2
        )
        breakout_extended = breakout_gap > 3

        # Keep the original breakout level as the reference entry.
        entry_trigger = round(breakout_level * 1.001, 2)
    else:
        # Retain the existing high-based trigger when there is no
        # confirmed recent breakout.
        entry_trigger = round(float(latest["high"]) * 1.001, 2)

    resistance, resistance_upside, resistance_status = get_resistance(
        daily, weekly, entry_trigger
    )

    score = 0
    reasons = []

    if weekly_pass:
        score += 40
        reasons.append("Weekly trend +40")
    elif near_qualifier:
        score += 20
        reasons.append("Near weekly qualification +20")

    if daily_trend:
        score += 15
        reasons.append("Daily EMA trend +15")

    if price_above_ema20:
        score += 5
        reasons.append("Price above EMA20 +5")
    elif 5 < distance <= 7:
        score += 10
        reasons.append("EMA20 entry zone +10")
    elif 4 < distance <= 5:
        score += 5
        reasons.append("Acceptable EMA20 distance +5")

    if stoch_strong:
        score += 15
        reasons.append("Strong Stoch momentum +15")
    elif stoch_positive:
        score += 10
        reasons.append("Positive Stoch momentum +10")
    elif stoch_recovering:
        score += 5
        reasons.append("Recovering Stoch momentum +5")

    if daily_st:
        score += 5
        reasons.append("Daily Supertrend +5")

    if ema50_rising:
        score += 5
        reasons.append("EMA50 rising +5")

    if volume_ok:
        score += 5
        reasons.append("Volume confirmation +5")

    if breakout_status == "CONFIRMED BREAKOUT":
        score += 5
        reasons.append("Recent resistance breakout +5")

    if resistance_upside is not None:
        if resistance_upside >= 8:
            score += 5
            reasons.append("Excellent resistance room +5")
        elif resistance_upside >= 5:
            score += 3
            reasons.append("Good resistance room +3")

    # Calculate stop-loss and dynamic target quality
    swing_low = float(daily["low"].tail(10).min())
    trade_atr = float(latest["ATR"])

    stop_candidate = round(
        swing_low - (0.5 * trade_atr), 2
    )

    stop = None
    risk_per_share = 0

    if 0 < stop_candidate < entry_trigger:
        stop = stop_candidate
        risk_per_share = entry_trigger - stop

        target_result = calculate_targets(
            daily,
            entry_trigger,
            stop,
            existing_resistance=resistance
        )
    else:
        target_result = {
            "T1": None,
            "T1 Source": "UNAVAILABLE",
            "T1 Reward/Risk": None,
            "T2": None,
            "T2 Source": "UNAVAILABLE",
            "T2 Reward/Risk": None,
            "Target Quality": "AVOID",
            "Target Status": "INVALID STOP-LOSS"
        }

    # Entry readiness
    breakout_exception = (
        breakout_status == "CONFIRMED BREAKOUT"
        and volume_ok
        and not breakout_extended
        and np.isfinite(distance_atr)
        and distance_atr < 1.5
    )

    breakout_caution = (
        breakout_status == "CONFIRMED BREAKOUT"
        and volume_ok
        and np.isfinite(distance_atr)
        and 1.5 <= distance_atr < 2
    )

    breakout_wait_retest = (
        breakout_status == "CONFIRMED BREAKOUT"
        and np.isfinite(distance_atr)
        and 2 <= distance_atr < 3
    )

    # Independent EMA20 recovery setup
    recovery_setup = (
        pullback_recovery
        and not stoch_overbought
        and extension_status != "EXTREME EXTENSION"
    )

    # Regular daily trend setup
    daily_setup = (
        daily_trend
        and price_above_ema20
        and extension_status not in [
            "EXTENDED",
            "EXTREME EXTENSION"
        ]
        and not stoch_overbought
    )

    if breakout_not_holding:
        readiness = "WAIT - BREAKOUT NOT HOLDING"
    elif breakout_extended:
        readiness = "WAIT - BREAKOUT EXTENDED"
    elif breakout_wait_retest:
        readiness = "WAIT - BREAKOUT RETEST"
    elif breakout_caution:
        readiness = "CAUTION - EXTENDED BREAKOUT"
    elif extension_status == "EXTREME EXTENSION":
        readiness = "AVOID - EXTREME EXTENSION"
    elif recovery_setup:
        readiness = "READY - EMA20 RECOVERY"
    elif extension_status == "EXTENDED" and not breakout_exception:
        readiness = "WAIT - EMA20 PULLBACK"
    elif distance < -2:
        readiness = "WAIT - PRICE"
    elif not price_above_ema20:
        readiness = "PULLBACK WATCH"
    elif stoch_overbought:
        readiness = "CAUTION - OVERBOUGHT"
    elif resistance_upside is not None and resistance_upside < 3:
        readiness = "WAIT - RESISTANCE"
    elif daily_setup or breakout_exception:
        readiness = "READY - DAILY SETUP"
    elif stoch_recovering:
        readiness = "EARLY WATCH - RECOVERING"
    else:
        readiness = "EARLY WATCH - MOMENTUM"

    # Signal
    if breakout_not_holding:
        signal = "WAIT - BREAKOUT NOT HOLDING"
    elif breakout_extended:
        signal = "EXTENDED"
    elif breakout_wait_retest or breakout_caution:
        signal = "PULLBACK WATCH"
    elif extension_status == "EXTREME EXTENSION":
        signal = "EXTENDED"
    elif extension_status == "EXTENDED" and not breakout_exception:
        signal = "PULLBACK WATCH"
    elif distance < -2:
        signal = "WAIT - PRICE"
    elif not price_above_ema20:
        signal = "PULLBACK WATCH"
    elif stoch_overbought:
        signal = "STRONG WATCH"
    elif resistance_upside is not None and resistance_upside < 3:
        signal = "WAIT - RESISTANCE"
    elif recovery_setup or daily_setup or breakout_exception:
        # Breakouts still require volume confirmation.
        if (
            breakout_status == "CONFIRMED BREAKOUT"
            and not volume_ok
        ):
            signal = "STRONG WATCH"
        else:
            signal = "BUY"
    else:
        signal = "STRONG WATCH"

    # Weekly trend qualification gate
    # Only confirmed bullish weekly trends can qualify for BUY.
    weekly_gate_applied = False

    if signal == "BUY" and not weekly_pass:
        weekly_gate_applied = True

        if near_qualifier:
            signal = "CLOSE WATCH"
            readiness = "CLOSE WATCH - WEEKLY NOT CONFIRMED"
        else:
            signal = "WAIT - WEEKLY TREND"
            readiness = "WAIT - WEEKLY TREND"

    
    # Final trade quality filter
    if signal in ["BUY", "STRONG WATCH"]:
        target_rr = target_result.get("T1 Reward/Risk")

        if resistance_upside is None:
            signal = "WAIT - RESISTANCE DATA"
            readiness = "WAIT - RESISTANCE DATA"

        elif resistance_upside < 3:
            signal = "WAIT - RESISTANCE"
            readiness = "WAIT - RESISTANCE"

        elif target_rr is None:
            signal = "AVOID - TARGET UNAVAILABLE"
            readiness = "AVOID - TARGET UNAVAILABLE"

        elif target_rr < 1:
            signal = "AVOID - POOR REWARD/RISK"
            readiness = "AVOID - POOR REWARD/RISK"

        elif target_rr < 1.5:
            signal = "STRONG WATCH"
            readiness = "CONDITIONAL - TARGET REWARD/RISK"

        elif target_rr < 2:
            signal = "STRONG WATCH"
            readiness = "GOOD - TARGET REWARD/RISK"

        else:
            readiness = "READY - TARGET QUALITY CONFIRMED"

    # Trade plan
    target = None
    quantity = 0
    capital = 0
    planned_risk = 0

    # Preserve the stop-loss calculated above
    if stop is not None and risk_per_share > 0:
        target = round(
            entry_trigger + (2 * risk_per_share), 2
        )

        if signal in ["BUY", "STRONG WATCH"]:
            quantity = int(3000 / risk_per_share)

            if quantity > 0:
                capital = round(
                    quantity * entry_trigger, 2
                )

                planned_risk = round(
                    quantity * risk_per_share, 2
                )

    return {
        "Rank Score": score,
        "Stock": symbol,
        "Signal": signal,
        "Entry Readiness": readiness,
        "Price": round(price, 2),
        "Data Date": latest["date"].strftime("%Y-%m-%d"),
        "Entry Trigger": entry_trigger,
        "Breakout Level": breakout_level if breakout_level is not None else "-",
        "Breakout Date": str(breakout_date.date()) if breakout_date is not None else "-",
        "Breakout Age (Days)": breakout_age if breakout_age is not None else "-",
        "Breakout Gap %": breakout_gap if breakout_gap is not None else "-",
        "Breakout Status": breakout_status,
        "Stop-Loss": stop if stop is not None else "-",
        "Target (2:1)": target if target is not None else "-",
        "Dynamic T1": target_result["T1"],
        "T1 Source": target_result["T1 Source"],
        "T1 Reward/Risk": target_result["T1 Reward/Risk"],
        "Dynamic T2": target_result["T2"],
        "T2 Source": target_result["T2 Source"],
        "T2 Reward/Risk": target_result["T2 Reward/Risk"],
        "Target Quality": target_result["Target Quality"],
        "Target Status": target_result["Target Status"],
        "Quantity": quantity,
        "Capital Required": capital,
        "Planned Risk": planned_risk,
        "Next Resistance": resistance if resistance is not None else "-",
        "Resistance Upside %": resistance_upside if resistance_upside is not None else "-",
        "Resistance Status": resistance_status,
        "Stoch Momentum": momentum,
        "Weekly": "PASS" if weekly_pass else "FAIL",
        "Weekly Failure Reason": weekly_failure_reason,
        "Weekly Gate Applied": "YES" if weekly_gate_applied else "NO",
        "Weekly Qualification": "PASS" if weekly_pass else ("CLOSE WATCH" if near_qualifier else "FAIL"),
        "Weekly EMA20": round(weekly_ema20, 2),
        "Weekly EMA50": round(weekly_ema50, 2),
        "Weekly RSI": round(weekly_rsi, 2),
        "Daily EMA Trend": "Bullish" if daily_trend else "Bearish",
        "Daily EMA20": round(ema20, 2),
        "Daily EMA50 Rising": "YES" if ema50_rising else "NO",
        "Daily ST": "Bullish" if daily_st else "Bearish",
        "EMA20 Distance %": round(distance, 2),
        "EMA20 Distance ATR": round(distance_atr, 2) if np.isfinite(distance_atr) else "-",
        "Extension Status": extension_status,
        "EMA20 Pullback Status": pullback_status,
        "Stoch RSI K": round(k, 2),
        "Stoch RSI D": round(d, 2),
        "Stoch Crossover": "YES" if stoch_cross else "NO",
        "Volume Confirmation": "PASS" if volume_ok else "WAIT",
        "Rank Explanation": "; ".join(reasons)
    }



def remove_incomplete_today_candle(candles):

    if candles is None or len(candles) == 0:
        return pd.DataFrame()

    df = pd.DataFrame(candles)

    if df.empty or "date" not in df.columns:
        return pd.DataFrame()

    dates = pd.to_datetime(df["date"], errors="coerce")

    if dates.dt.tz is not None:
        dates = (
            dates.dt.tz_convert(IST)
            .dt.tz_localize(None)
        )

    df["date"] = dates
    df = df.dropna(subset=["date"]).copy()

    now = datetime.now(IST)
    today = pd.Timestamp(now.date())

    cutoff_reached = (
        now.strftime("%H:%M") >= COMPLETED_CANDLE_CUTOFF
    )

    if not cutoff_reached:
        df = df[df["date"].dt.normalize() < today].copy()

    return (
        df.sort_values("date")
        .reset_index(drop=True)
    )


def scan_flat_base_stock(kite, symbol, candles=None, token=None):

    if token is None:
        token = get_instrument_token(kite, symbol)

    if token is None:
        raise ValueError("NSE instrument token not found")

    if candles is None:
        candles = get_historical_data(
            kite,
            token,
            interval="day",
            days=HISTORY_DAYS,
            symbol=symbol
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



