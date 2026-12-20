import streamlit as st
import pandas as pd
import numpy as np

from kiteconnect import KiteConnect
from zerodha_data import connect_zerodha, get_historical_data, get_live_prices
from instruments import get_instrument_token
from universe import get_nifty200_stocks
from strategy import (
    calculate_indicators,
    convert_daily_to_weekly,
    convert_daily_to_monthly
)
from multi_year import (
    calculate_multi_year_levels,
    confirm_weekly_breakout,
    assess_daily_entry,
    convert_daily_to_completed_weekly
)
from supertrend import calculate_supertrend
from target_engine import calculate_targets
from ui_theme import apply_dashboard_theme


st.set_page_config(
    page_title="Trade Radar",
    page_icon="📈",
    layout="wide"
)


apply_dashboard_theme()


st.markdown(
    """
    <div style="
        padding: 20px 22px;
        margin: 4px 0 18px 0;
        border: 1px solid #29415E;
        border-radius: 18px;
        background: linear-gradient(120deg, #14263D 0%, #102033 58%, #123B43 100%);
        box-shadow: 0 10px 28px rgba(0,0,0,.18);
    ">
        <div style="font-size:12px; letter-spacing:1.7px; font-weight:750;
                    color:#66D9C8; margin-bottom:7px;">
            NIFTY 200 · MARKET SCANNER
        </div>
        <div style="font-size:clamp(25px, 3vw, 34px); line-height:1.15;
                    font-weight:850; color:#F3F7FC; margin-bottom:8px;">
            Trade Radar
        </div>
        <div style="font-size:14px; color:#B8C8DC; line-height:1.55;">
            Swing &amp; positional setups · Daily + weekly trend confirmation
        </div>
        <div style="display:flex; flex-wrap:wrap; gap:8px; margin-top:15px;">
            <span style="padding:6px 10px; border-radius:20px;
                         background:#1B3A50; color:#8DE6D9; font-size:11px;
                         font-weight:700;">EMA20 PULLBACK</span>
            <span style="padding:6px 10px; border-radius:20px;
                         background:#1B3A50; color:#8DE6D9; font-size:11px;
                         font-weight:700;">BREAKOUT RETEST</span>
            <span style="padding:6px 10px; border-radius:20px;
                         background:#27364A; color:#D0D9E6; font-size:11px;
                         font-weight:700;">NO AUTOMATIC ORDERS</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("Strategy Settings", expanded=False):
    st.write("Weekly EMA20 above EMA50")
    st.write("Weekly Supertrend bullish")
    st.write("Weekly RSI above 50")
    st.write("Daily EMA20 above EMA50")
    st.write("Preferred entry: within 5% of Daily EMA20")
    st.write("Stochastic RSI: flexible momentum confirmation")
    st.write("Recent breakout: last 3 completed sessions, within 3% of breakout level")
    st.write("Maximum planned risk per trade: ₹3,000")

st.divider()
st.subheader("Zerodha Connection")

api_key = st.secrets["ZERODHA_API_KEY"]
api_secret = st.secrets["ZERODHA_API_SECRET"]
access_token = st.secrets.get("ZERODHA_ACCESS_TOKEN", "")

kite = KiteConnect(api_key=api_key)
request_token = st.query_params.get("request_token")


def show_login_button():
    st.write("Connect your Zerodha account to use the scanner.")
    st.link_button("Login with Zerodha", kite.login_url())


def process_login():
    try:
        data = kite.generate_session(
            request_token,
            api_secret=api_secret
        )
        st.success("Zerodha login successful!")
        st.write("Copy this access token into Streamlit Secrets:")
        st.code(data["access_token"])
        st.info(
            "Save it as ZERODHA_ACCESS_TOKEN in Streamlit Secrets."
        )
    except Exception as e:
        st.error(f"Login failed: {e}")
        show_login_button()


connected = False

# Always exchange a fresh Zerodha callback token first, even if an older
# access token happens to remain valid in Streamlit Secrets.
if request_token:
    process_login()
elif access_token:
    try:
        kite.set_access_token(access_token)
        kite.profile()
        connected = True
        st.success("Zerodha Connected!")
    except Exception:
        st.warning("Your saved access token is invalid or expired.")
        show_login_button()
else:
    show_login_button()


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


def scan_stock(kite, symbol):
    token = get_instrument_token(kite, symbol)

    if not token:
        raise ValueError("Instrument token not found")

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


def analyze_stock_for_learning(kite, symbol):
    try:
        token = get_instrument_token(kite, symbol)

        if not token:
            return None, f"Instrument token not found for {symbol}"

        candles = get_historical_data(
            kite,
            token,
            interval="day",
            days=400
        )

        if not candles:
            return None, "No historical data available."

        daily = pd.DataFrame(candles)
        daily["date"] = pd.to_datetime(daily["date"])
        daily = daily.sort_values("date").reset_index(drop=True)
        daily = keep_completed_daily_candles(daily)

        if len(daily) < 100:
            return None, "Insufficient completed daily data."

        daily = calculate_indicators(daily)
        daily = calculate_supertrend(daily, 10, 2)

        weekly = convert_daily_to_weekly(daily)
        weekly = calculate_indicators(weekly)
        weekly = calculate_supertrend(weekly, 10, 2)

        monthly = convert_daily_to_monthly(daily)
        monthly = calculate_indicators(monthly)
        monthly = calculate_supertrend(monthly, 10, 2)

        if len(weekly) < 20 or len(monthly) < 5:
            return None, "Insufficient weekly or monthly data."

        latest = daily.iloc[-1]
        week = weekly.iloc[-1]
        month = monthly.iloc[-1]

        result = {
            "Stock": symbol,
            "Data Date": latest["date"],
            "Price": latest["close"],

            "Daily EMA20": latest.get("EMA20"),
            "Daily EMA50": latest.get("EMA50"),
            "Daily RSI": latest.get("RSI"),
            "Daily ADX": latest.get("ADX"),
            "Daily Stoch K": latest.get("Stoch_K"),
            "Daily Stoch D": latest.get("Stoch_D"),

            "Weekly EMA20": week.get("EMA20"),
            "Weekly EMA50": week.get("EMA50"),
            "Weekly RSI": week.get("RSI"),

            "Monthly EMA20": month.get("EMA20"),
            "Monthly EMA50": month.get("EMA50"),
            "Monthly RSI": month.get("RSI"),

            "Daily Data": daily,
            "Weekly Data": weekly,
            "Monthly Data": monthly
        }

        return result, None

    except Exception as e:
        return None, str(e)


@st.cache_resource
def get_scan_store():
    return {
        "results": None,
        "stocks_count": 0,
        "scan_time": None,
        "data_date": None,
        "error_count": 0
    }


scan_store = get_scan_store()

# Hydrate the legacy Trade Radar dashboard from the unified Scan All snapshot.
# This keeps the detailed page useful after running Scan All on the home page.
if st.session_state.get("trade_radar_results") is not None:
    scan_store["results"] = st.session_state["trade_radar_results"]
    scan_store["stocks_count"] = st.session_state.get("trade_radar_stocks_count", 0)
    scan_store["scan_time"] = st.session_state.get("trade_radar_scan_time")
    if "Data Date" in scan_store["results"].columns:
        _valid_dates = pd.to_datetime(
            scan_store["results"]["Data Date"], errors="coerce"
        ).dropna()
        scan_store["data_date"] = (
            _valid_dates.max().strftime("%d-%m-%Y")
            if not _valid_dates.empty else "Unavailable"
        )
    scan_store["error_count"] = int(
        (scan_store["results"].get("Signal", pd.Series(dtype=str)) == "ERROR").sum()
    )

st.divider()
st.subheader("Trade Radar — Individual Scan")
st.caption("For the daily combined run, use Daily Overview → Run Scan All. This button runs Trade Radar only.")

if st.button("Run Trade Radar Only / Scan Again", key="trade_radar_only"):

    if not connected:
        st.error("Please connect Zerodha before running the scanner.")

    else:
        try:
            stocks = get_nifty200_stocks()
            st.write(f"Stocks in universe: {len(stocks)}")

            results = []
            progress = st.progress(0)
            status = st.empty()

            for i, symbol in enumerate(stocks):
                status.write(
                    f"Scanning {symbol} ({i + 1}/{len(stocks)})"
                )

                try:
                    results.append(scan_stock(kite, symbol))
                except Exception as e:
                    results.append({
                        "Rank Score": 0,
                        "Stock": symbol,
                        "Signal": "ERROR",
                        "Entry Readiness": "ERROR",
                        "Rank Explanation": str(e)
                    })

                progress.progress((i + 1) / len(stocks))
                
            # Fetch live CMP separately after technical scanning.
            # This does not change completed-candle calculations.
            live_prices = get_live_prices(kite, stocks)

            for result in results:
                symbol = result.get("Stock")

                if symbol:
                    result["Live CMP"] = live_prices.get(symbol)


            results_df = pd.DataFrame(results)

            results_df = results_df.sort_values(
                "Rank Score", ascending=False
            ).reset_index(drop=True)

            scan_store["results"] = results_df
            scan_store["stocks_count"] = len(stocks)
            scan_store["scan_time"] = pd.Timestamp.now(
                tz="Asia/Kolkata"
            ).strftime("%d-%m-%Y %I:%M:%S %p")
            st.session_state["trade_radar_results"] = results_df
            st.session_state["trade_radar_scan_time"] = scan_store["scan_time"]
            st.session_state["trade_radar_stocks_count"] = scan_store["stocks_count"]

            if "Data Date" in results_df.columns:
                valid_dates = pd.to_datetime(
                    results_df["Data Date"],
                    errors="coerce"
                ).dropna()
            else:
                valid_dates = pd.Series(dtype="datetime64[ns]")

            scan_store["data_date"] = (
                valid_dates.max().strftime("%d-%m-%Y")
                if not valid_dates.empty else "Unavailable"
            )

            scan_store["error_count"] = int(
                (results_df["Signal"] == "ERROR").sum()
            )

        except Exception as e:
            st.error(f"Scanner could not start: {e}")


# --------------------------------------------------
# TRADE RADAR DASHBOARD
# Display previously saved results after every page refresh
# --------------------------------------------------
            
results_df = scan_store["results"]

if results_df is not None:

    # Scan freshness
    st.subheader("🕒 Scan Freshness")

    scan_time = scan_store.get("scan_time")
    data_date = scan_store.get("data_date", "Unavailable")
    error_count = scan_store.get("error_count", 0)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Last Scan (IST)",
        scan_time if scan_time else "Not recorded"
    )
    col2.metric("Latest Market Data", data_date)
    col3.metric("Stocks with Errors", error_count)

    if error_count > 0:
        st.warning(
            f"{error_count} stocks could not be scanned. "
            "Review ERROR entries before relying on rankings."
        )

    successful = len(
        results_df[results_df["Signal"] != "ERROR"]
    )

    st.success(
        f"Scan results loaded. Successful: "
        f"{successful} / {scan_store['stocks_count']}"
    )

    # Add safe defaults for fields used by dashboard display.
    dashboard_df = results_df.copy()

    required_columns = [
        "Signal",
        "EMA20 Pullback Status",
        "Breakout Status",
        "Entry Readiness",
        "Extension Status",
        "Rank Score"
    ]

    for column in required_columns:
        if column not in dashboard_df.columns:
            dashboard_df[column] = ""

    signal = dashboard_df["Signal"].fillna("").astype(str)
    pullback = dashboard_df["EMA20 Pullback Status"].fillna("").astype(str)
    breakout = dashboard_df["Breakout Status"].fillna("").astype(str)
    readiness = dashboard_df["Entry Readiness"].fillna("").astype(str)

    # Describe the setup pattern independently from the action category.
    dashboard_df["Setup Type"] = "REGULAR TREND"

    dashboard_df.loc[
        pullback == "EMA20 APPROACH",
        "Setup Type"
    ] = "EMA20 APPROACH"

    dashboard_df.loc[
        pullback == "SUPPORT TESTED - WAIT",
        "Setup Type"
    ] = "EMA20 SUPPORT TEST"

    dashboard_df.loc[
        breakout == "CONFIRMED BREAKOUT",
        "Setup Type"
    ] = "FRESH BREAKOUT"

    dashboard_df.loc[
        readiness == "WAIT - BREAKOUT RETEST",
        "Setup Type"
    ] = "BREAKOUT RETEST PENDING"

    dashboard_df.loc[
        pullback == "RECOVERY CONFIRMED",
        "Setup Type"
    ] = "EMA20 SUPPORT BOUNCE"

    # Assign exactly one primary dashboard category to each stock.
    conditions = [
        signal == "BUY",
        signal == "STRONG WATCH",
        pullback == "RECOVERY CONFIRMED",
        (
            (breakout == "CONFIRMED BREAKOUT")
            & (readiness == "WAIT - BREAKOUT RETEST")
        ),
        pullback == "SUPPORT TESTED - WAIT"
    ]

    categories = [
        "BUY NOW",
        "STRONG WATCH",
        "EMA20 SUPPORT BOUNCE",
        "BREAKOUT - WAIT FOR RETEST",
        "EMA20 SUPPORT TEST"
    ]

    dashboard_df["Dashboard Category"] = np.select(
        conditions,
        categories,
        default="WAIT / AVOID"
    )

    action_map = {
        "BUY NOW": "REVIEW BUY - CHECK RISK",
        "STRONG WATCH": "WAIT FOR ENTRY TRIGGER",
        "EMA20 SUPPORT BOUNCE": "REVIEW BOUNCE - CHECK ENTRY",
        "BREAKOUT - WAIT FOR RETEST": "WAIT FOR RETEST CONFIRMATION",
        "EMA20 SUPPORT TEST": "WAIT FOR BULLISH RECOVERY",
        "WAIT / AVOID": "NO VALID IMMEDIATE SETUP"
    }

    dashboard_df["Today's Action"] = (
        dashboard_df["Dashboard Category"].map(action_map)
    )

    category_order = {
        "BUY NOW": 1,
        "STRONG WATCH": 2,
        "EMA20 SUPPORT BOUNCE": 3,
        "BREAKOUT - WAIT FOR RETEST": 4,
        "EMA20 SUPPORT TEST": 5,
        "WAIT / AVOID": 6
    }

    dashboard_df["Dashboard Priority"] = (
        dashboard_df["Dashboard Category"].map(category_order)
    )

    dashboard_df["Rank Score"] = pd.to_numeric(
        dashboard_df["Rank Score"],
        errors="coerce"
    ).fillna(0)
        
    # Opportunity Priority Score (0-100)

    # 1. Weekly trend: maximum 15
    weekly_points = np.where(
        dashboard_df["Weekly"].astype(str) == "PASS", 15, 0
    )

    # 2. Daily trend: maximum 15
    daily_ema_points = np.where(
        dashboard_df["Daily EMA Trend"].astype(str) == "Bullish", 8, 0
    )

    daily_st_points = np.where(
        dashboard_df["Daily ST"].astype(str) == "Bullish", 7, 0
    )

    # 3. Entry setup quality: maximum 15
    pullback_status = dashboard_df["EMA20 Pullback Status"].astype(str)
    readiness_status = dashboard_df["Entry Readiness"].astype(str)
    signal_status = dashboard_df["Signal"].astype(str)

    entry_points = np.select(
        [
            signal_status == "BUY",
            signal_status == "STRONG WATCH",
            pullback_status == "RECOVERY CONFIRMED",
            readiness_status == "WAIT - BREAKOUT RETEST",
            pullback_status == "SUPPORT TESTED - WAIT"
        ],
        [15, 12, 10, 6, 5],
        default=0
    )

    # 4. Volume confirmation: maximum 5
    volume_points = np.where(
        dashboard_df["Volume Confirmation"].astype(str) == "PASS", 5, 0
    )

    # 5. Resistance upside: maximum 10
    resistance_values = pd.to_numeric(
        dashboard_df["Resistance Upside %"],
        errors="coerce"
    )

    resistance_points = np.select(
        [
            resistance_values >= 8,
            resistance_values >= 5,
            resistance_values >= 3
        ],
        [10, 8, 5],
        default=0
    )

    # 6. T1 Reward/Risk: maximum 15
    rr_values = pd.to_numeric(
        dashboard_df["T1 Reward/Risk"],
        errors="coerce"
    )

    reward_risk_points = np.select(
        [
            rr_values >= 2,
            rr_values >= 1.5,
            rr_values >= 1
        ],
        [15, 10, 5],
        default=0
    )

    # 7. Calculate target returns from planned entry
    entry_price = pd.to_numeric(
        dashboard_df["Entry Trigger"], errors="coerce"
    )

    target_1 = pd.to_numeric(
        dashboard_df["Dynamic T1"], errors="coerce"
    )

    target_2 = pd.to_numeric(
        dashboard_df["Dynamic T2"], errors="coerce"
    )

    dashboard_df["T1 Return from Entry %"] = np.where(
        entry_price > 0,
        ((target_1 - entry_price) / entry_price * 100).round(2),
        np.nan
    )

    dashboard_df["T2 Return from Entry %"] = np.where(
        entry_price > 0,
        ((target_2 - entry_price) / entry_price * 100).round(2),
        np.nan
    )

    # 8. T1 return potential: maximum 15
    t1_return = dashboard_df["T1 Return from Entry %"]

    t1_return_points = np.select(
        [
            t1_return >= 8,
            t1_return >= 6,
            t1_return >= 4,
            t1_return >= 2,
            t1_return > 0
        ],
        [15, 12, 9, 6, 3],
        default=0
    )

    # 9. T2 return potential: maximum 10
    t2_return = dashboard_df["T2 Return from Entry %"]

    t2_return_points = np.select(
        [
            t2_return >= 12,
            t2_return >= 8,
            t2_return >= 5,
            t2_return >= 2,
            t2_return > 0
        ],
        [10, 8, 6, 3, 1],
        default=0
    )

        # Final opportunity score
    dashboard_df["Opportunity Priority Score"] = (
        weekly_points
        + daily_ema_points
        + daily_st_points
        + entry_points
        + volume_points
        + resistance_points
        + reward_risk_points
        + t1_return_points
        + t2_return_points
    )

    dashboard_df = dashboard_df.sort_values(
        by=[
            "Opportunity Priority Score",
            "Dashboard Priority",
            "Rank Score"
        ],
        ascending=[False, True, False]
    ).reset_index(drop=True)

    # Dashboard summary
    st.divider()
    st.subheader("⭐ Today's Trading Priority")
    st.caption(
        "One primary category per stock. Rank Score orders stocks "
        "within each category. Watch and setup categories are not BUY signals."
    )

    counts = dashboard_df["Dashboard Category"].value_counts()

    col1, col2, col3 = st.columns(3)
    col1.metric("BUY NOW", int(counts.get("BUY NOW", 0)))
    col2.metric("STRONG WATCH", int(counts.get("STRONG WATCH", 0)))
    col3.metric(
        "EMA20 BOUNCE",
        int(counts.get("EMA20 SUPPORT BOUNCE", 0))
    )

    col1, col2, col3 = st.columns(3)
    col1.metric(
        "BREAKOUT RETEST",
        int(counts.get("BREAKOUT - WAIT FOR RETEST", 0))
    )
    col2.metric(
        "EMA20 SUPPORT TEST",
        int(counts.get("EMA20 SUPPORT TEST", 0))
    )
    col3.metric(
        "WAIT / AVOID",
        int(counts.get("WAIT / AVOID", 0))
    )

    # Main opportunity shortlist
    st.subheader("📊 Opportunity Shortlist")

    opportunity_df = dashboard_df[
        dashboard_df["Dashboard Category"] != "WAIT / AVOID"
    ].copy()   
    # Calculate potential upside from current market price
    current_price = pd.to_numeric(
        opportunity_df["Price"], errors="coerce"
    )

    target_1 = pd.to_numeric(
        opportunity_df["Dynamic T1"], errors="coerce"
    )

    target_2 = pd.to_numeric(
        opportunity_df["Dynamic T2"], errors="coerce"
    )

    opportunity_df["T1 Upside %"] = (
        (target_1 - current_price) / current_price * 100
    ).round(2)

    opportunity_df["T2 Upside %"] = (
        (target_2 - current_price) / current_price * 100
    ).round(2)

    display_columns = [
        "Dashboard Category",
        "Stock",
        "Signal",
        "Setup Type",
        "Opportunity Priority Score",
        "Rank Score",
        "Price",
        "Entry Readiness",
        "Entry Trigger",
        "Stop-Loss",
        "Dynamic T1",
        "T1 Upside %",
        "T1 Reward/Risk",
        "Dynamic T2",
        "T2 Upside %",
        "T2 Reward/Risk",
        "Target Quality",
        "Quantity",
        "Capital Required",
        "Planned Risk",
        "Today's Action"
    ]

    available_columns = [
        column for column in display_columns
        if column in opportunity_df.columns
    ]

    
    if not opportunity_df.empty:

        
        def card_value(value, prefix="", suffix="", decimals=2):
            if pd.isna(value):
                return "—"
            try:
                return f"{prefix}{float(value):,.{decimals}f}{suffix}"
            except (TypeError, ValueError):
                return str(value)

        category_colors = {
            "BUY NOW": ("#DCFCE7", "#166534"),
            "STRONG WATCH": ("#FEF3C7", "#92400E"),
            "EMA20 SUPPORT BOUNCE": ("#CCFBF1", "#115E59"),
            "BREAKOUT RETEST": ("#EDE9FE", "#5B21B6"),
            "EMA20 SUPPORT TEST": ("#DBEAFE", "#1E40AF"),
            "WAIT / AVOID": ("#FEE2E2", "#991B1B")
        }

                # =====================================
        # CLICKABLE CATEGORY FILTER
        # =====================================

        category_counts = (
            opportunity_df["Dashboard Category"]
            .fillna("—")
            .astype(str)
            .value_counts()
            .to_dict()
        )

        filter_options = ["ALL STOCKS"] + list(category_colors.keys())

        st.markdown("### FILTER STOCKS BY CATEGORY")

        selected_category = st.radio(
            "Select category",
            options=filter_options,
            horizontal=True,
            key="dashboard_category_filter",
            format_func=lambda x: (
                f"{x} ({len(opportunity_df) if x == 'ALL STOCKS' else category_counts.get(x, 0)})"
            ),
            label_visibility="collapsed"
        )

        if selected_category == "ALL STOCKS":
            filtered_opportunity_df = opportunity_df.copy()
        else:
            filtered_opportunity_df = opportunity_df[
                opportunity_df["Dashboard Category"].astype(str)
                == selected_category
            ]

        if filtered_opportunity_df.empty:
            st.info("No stocks found in this category.")

        for _, row in filtered_opportunity_df.iterrows():

            with st.container(border=True):

                stock = row.get("Stock", "—")
                category = str(row.get("Dashboard Category", "—"))
                setup = row.get("Setup Type", "—")

                score = pd.to_numeric(
                    row.get("Opportunity Priority Score"),
                    errors="coerce"
                )

                score_value = (
                    0 if pd.isna(score)
                    else max(0, min(100, float(score)))
                )
                st.markdown(f"### {stock}")

                badge_color = "gray"
                if category == "BUY NOW":
                    badge_color = "green"
                elif category == "STRONG WATCH":
                    badge_color = "orange"
                elif category == "EMA20 SUPPORT TEST":
                    badge_color = "blue"
                elif category == "BREAKOUT RETEST":
                    badge_color = "violet"
                elif category == "WAIT / AVOID":
                    badge_color = "red"

                st.badge(category, color=badge_color)
                st.caption(f"Setup: {setup}")

                st.markdown(
                    f"""
                    <div style="
                        display:flex;
                        justify-content:space-between;
                        align-items:center;
                        margin-top:8px;
                    ">
                        <span style="color:#526782;font-size:13px;">
                            OPPORTUNITY SCORE
                        </span>
                        <span style="
                            color:#087F68;
                            font-size:22px;
                            font-weight:800;
                        ">{score_value:.0f}/100</span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                score_label = "WEAK"
                score_color = "red"

                if score_value >= 80:
                    score_label = "EXCELLENT"
                    score_color = "green"
                elif score_value >= 65:
                    score_label = "GOOD"
                    score_color = "blue"
                elif score_value >= 50:
                    score_label = "MODERATE"
                    score_color = "orange"

                st.badge(score_label, color=score_color)

                st.progress(score_value / 100)

                col1, col2 = st.columns(2)

                
                with col1:
                    st.markdown("**LIVE CMP**")
                    live_cmp = row.get("Live CMP")

                    if pd.notna(live_cmp):
                        st.markdown(
                            f"### {card_value(live_cmp, prefix='₹')}"
                        )
                    else:
                        st.markdown(
                            f"### {card_value(row.get('Price'), prefix='₹')}"
                        )
                        st.caption("Live CMP unavailable — showing candle close")

                    st.caption(
                        f"Completed candle close: "
                        f"{card_value(row.get('Price'), prefix='₹')}"
                    )

                    st.markdown("**ENTRY TRIGGER**")

                    st.markdown(
                        f"<span style='color:#2563EB;font-size:22px;"
                        f"font-weight:800;'>"
                        f"{card_value(row.get('Entry Trigger'), prefix='₹')}"
                        f"</span>",
                        unsafe_allow_html=True
                    )

                with col2:
                    st.markdown("**STOP-LOSS**")
                    st.markdown(
                        f"### <span style='color:#DC2626'>"
                        f"{card_value(row.get('Stop-Loss'), prefix='₹')}"
                        f"</span>",
                        unsafe_allow_html=True
                    )

                    st.markdown("**QUANTITY**")
                    st.markdown(
                        f"### {card_value(row.get('Quantity'), decimals=0)} shares"
                    )

                st.divider()

                st.markdown(
                    """
                    <div style="
                        color:#087F68;
                        font-weight:800;
                        font-size:15px;
                    ">TARGET LEVELS</div>
                    """,
                    unsafe_allow_html=True
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**T1 TARGET**")
                    st.markdown(
                        f"### <span style='color:#087F68'>"
                        f"{card_value(row.get('Dynamic T1'), prefix='₹')}"
                        f"</span>",
                        unsafe_allow_html=True
                    )
                    st.caption(
                        f"Upside: {card_value(row.get('T1 Upside %'), suffix='%')}"
                    )
                    st.caption(
                        f"R/R: {card_value(row.get('T1 Reward/Risk'))}"
                    )

                with col2:
                    st.markdown("**T2 TARGET**")
                    st.markdown(
                        f"### <span style='color:#087F68'>"
                        f"{card_value(row.get('Dynamic T2'), prefix='₹')}"
                        f"</span>",
                        unsafe_allow_html=True
                    )
                    st.caption(
                        f"Upside: {card_value(row.get('T2 Upside %'), suffix='%')}"
                    )
                    st.caption(
                        f"R/R: {card_value(row.get('T2 Reward/Risk'))}"
                    )

                col1, col2 = st.columns(2)

                with col1:
                    st.caption(
                        f"Capital: {card_value(row.get('Capital Required'), prefix='₹')}"
                    )

                with col2:
                    st.caption(
                        f"Planned Risk: {card_value(row.get('Planned Risk'), prefix='₹')}"
                    )

                with st.expander("Technical Details"):
                    st.write(
                        "**Entry Readiness:**",
                        row.get("Entry Readiness", "—")
                    )
                    st.write(
                        "**Target Quality:**",
                        row.get("Target Quality", "—")
                    )
                    st.write(
                        "**Weekly Trend:**",
                        row.get("Weekly", "—")
                    )
                    st.write(
                        "**Daily EMA Trend:**",
                        row.get("Daily EMA Trend", "—")
                    )
                    st.write(
                        "**Daily Supertrend:**",
                        row.get("Daily ST", "—")
                    )
                    st.write(
                        "**Volume Confirmation:**",
                        row.get("Volume Confirmation", "—")
                    )

    else:
        st.info(
            "No active opportunities today. "
            "Do not force a trade."
        )



    # Wait / avoid list
    wait_df = dashboard_df[
        dashboard_df["Dashboard Category"] == "WAIT / AVOID"
    ].copy()

    with st.expander(
        f"⏳ WAIT / AVOID — {len(wait_df)} Stocks",
        expanded=False
    ):
        wait_columns = [
            "Stock",
            "Signal",
            "Entry Readiness",
            "Setup Type",
            "Price",
            "EMA20 Distance %",
            "Extension Status",
            "Resistance Status",
            "Weekly Failure Reason",
            "Today's Action"
        ]

        available_wait_columns = [
            column for column in wait_columns
            if column in wait_df.columns
        ]

        st.dataframe(
            wait_df[available_wait_columns],
            use_container_width=True,
            hide_index=True
        )

    # Full scanner filters
    st.divider()
    st.subheader("🔎 Full Scanner Filters")

    signal_options = ["ALL"] + sorted(
        results_df["Signal"].dropna().astype(str).unique().tolist()
    )

    selected_signal = st.selectbox(
        "Filter by Signal",
        signal_options,
        key="dashboard_signal_filter"
    )

    pullback_source = (
        results_df["EMA20 Pullback Status"]
        if "EMA20 Pullback Status" in results_df.columns
        else pd.Series(dtype=str)
    )

    pullback_options = ["ALL"] + sorted(
        pullback_source.dropna().astype(str).unique().tolist()
    )

    selected_pullback = st.selectbox(
        "Filter by EMA20 Pullback Status",
        pullback_options,
        key="dashboard_pullback_filter"
    )

    filtered_df = results_df.copy()

    if selected_signal != "ALL":
        filtered_df = filtered_df[
            filtered_df["Signal"].astype(str) == selected_signal
        ].copy()

    if selected_pullback != "ALL" and "EMA20 Pullback Status" in filtered_df.columns:
        filtered_df = filtered_df[
            filtered_df["EMA20 Pullback Status"].astype(str) == selected_pullback
        ].copy()

    with st.expander(
        "📋 All Scanner Results — Full Nifty 200",
        expanded=False
    ):
        st.write(f"Showing {len(filtered_df)} stocks")
        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )
        st.download_button(
            "Download Scanner Results CSV",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="trade_radar_results.csv",
            mime="text/csv"
        )

else:
    st.info("Press Run Combined Scanner to scan the Nifty 200.")
    st.divider()


# --------------------------------------------------
# STOCK LEARNING
# --------------------------------------------------

st.subheader("📚 Stock Learning")

if not connected:
    st.info("Connect Zerodha to use Stock Learning.")

else:
    learning_stocks = get_nifty200_stocks()

    selected_learning_stock = st.selectbox(
        "Select a Nifty 200 stock",
        learning_stocks,
        key="stock_learning_symbol"
    )

    if st.button("Analyze Selected Stock", key="analyze_learning_stock"):
        with st.spinner(f"Analyzing {selected_learning_stock}..."):
            learning_result, learning_error = analyze_stock_for_learning(
                kite,
                selected_learning_stock
            )

            if learning_error:
                st.error(learning_error)
                st.session_state.pop("stock_learning_result", None)
            else:
                st.session_state["stock_learning_result"] = learning_result

    if "stock_learning_result" in st.session_state:
        data = st.session_state["stock_learning_result"]

        st.markdown("### Stock Overview")

        col1, col2, col3 = st.columns(3)
        col1.metric("Stock", data["Stock"])
        col2.metric("Latest Price", f"₹{data['Price']:.2f}")
        col3.metric(
            "Data Date",
            pd.Timestamp(data["Data Date"]).strftime("%d-%b-%Y")
        )

        st.markdown("### Trend Analysis")

        trend_table = pd.DataFrame({
            "Timeframe": ["Monthly", "Weekly", "Daily"],
            "EMA20": [
                data["Monthly EMA20"],
                data["Weekly EMA20"],
                data["Daily EMA20"]
            ],
            "EMA50": [
                data["Monthly EMA50"],
                data["Weekly EMA50"],
                data["Daily EMA50"]
            ],
            "RSI": [
                data["Monthly RSI"],
                data["Weekly RSI"],
                data["Daily RSI"]
            ]
        })

        st.dataframe(
            trend_table.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Daily Technical Indicators")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "RSI",
            "N/A" if pd.isna(data["Daily RSI"]) else f"{data['Daily RSI']:.1f}"
        )

        col2.metric(
            "ADX",
            "N/A" if pd.isna(data["Daily ADX"]) else f"{data['Daily ADX']:.1f}"
        )

        col3.metric(
            "Stoch RSI K",
            "N/A" if pd.isna(data["Daily Stoch K"]) else f"{data['Daily Stoch K']:.1f}"
        )

        col4.metric(
            "Stoch RSI D",
            "N/A" if pd.isna(data["Daily Stoch D"]) else f"{data['Daily Stoch D']:.1f}"
        )

        st.markdown("### Recent Price Data")

        recent_data = data["Daily Data"].tail(10)[
            ["date", "close", "EMA20", "EMA50", "RSI"]
        ].copy()

        recent_data["date"] = recent_data["date"].dt.strftime("%d-%b-%Y")

        st.dataframe(
            recent_data.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "This is an educational stock analysis. "
            "It does not place orders or automatically recommend a trade."
        )


# --------------------------------------------------
# DYNAMIC TARGET ENGINE TEST
# --------------------------------------------------

st.divider()
st.subheader("🧪 Dynamic Target Engine Test")

if st.button("Test Dynamic Targets - 4 Stocks"):

    if not connected:
        st.error("Please connect Zerodha first.")

    else:
        test_stocks = [
            "KARURVYSYA",
            "DLF",
            "FEDERALBNK",
            "AUROPHARMA"
        ]

        target_results = []

        for symbol in test_stocks:
            st.markdown(f"### {symbol}")

            try:
                token = get_instrument_token(kite, symbol)

                if not token:
                    raise ValueError("Instrument token not found")

                candles = get_historical_data(
                    kite,
                    token,
                    interval="day",
                    days=2000
                )

                stock_df = pd.DataFrame(candles)

                if stock_df.empty or len(stock_df) < 50:
                    st.warning(
                        f"{symbol}: Insufficient historical data."
                    )
                    continue

                stock_df["date"] = pd.to_datetime(
                    stock_df["date"]
                )

                stock_df = stock_df.sort_values(
                    "date"
                ).reset_index(drop=True)

                # Exclude today's incomplete candle.
                stock_df = keep_completed_daily_candles(stock_df)

                if len(stock_df) < 50:
                    st.warning(
                        f"{symbol}: Insufficient completed candles."
                    )
                    continue

                # Apply the same ATR calculation as the main scanner.
                stock_df = calculate_supertrend(
                    stock_df,
                    period=10,
                    multiplier=2
                )

                latest = stock_df.iloc[-1]
                entry = float(latest["close"])

                swing_low = float(
                    stock_df["low"].tail(10).min()
                )

                atr = float(latest["ATR"])

                if pd.isna(atr) or atr <= 0:
                    st.warning(
                        f"{symbol}: Invalid ATR calculation."
                    )
                    continue

                stop = round(
                    swing_low - (0.5 * atr),
                    2
                )

                if stop <= 0 or stop >= entry:
                    st.warning(
                        f"{symbol}: Invalid test stop-loss."
                    )
                    continue

                # Calculate existing daily and weekly resistance.
                test_weekly = convert_daily_to_completed_weekly(
                    stock_df
                )

                resistance, resistance_upside, resistance_status = (
                    get_resistance(
                        stock_df,
                        test_weekly,
                        entry
                    )
                )

                # Pass existing resistance into the target engine.
                target_result = calculate_targets(
                    stock_df,
                    entry,
                    stop,
                    existing_resistance=resistance
                )

                st.write("Existing Resistance:", resistance)
                st.write("Resistance Upside %:", resistance_upside)
                st.write("Resistance Status:", resistance_status)

                st.write("Latest completed date:", latest["date"].date())
                st.write("Test entry:", round(entry, 2))
                st.write("Test stop:", stop)

                st.write("T1:", target_result["T1"])
                st.write("T1 Source:", target_result["T1 Source"])
                st.write(
                    "T1 Reward/Risk:",
                    target_result["T1 Reward/Risk"]
                )

                st.write("T2:", target_result["T2"])
                st.write("T2 Source:", target_result["T2 Source"])
                st.write(
                    "T2 Reward/Risk:",
                    target_result["T2 Reward/Risk"]
                )

                st.write(
                    "2R Benchmark:",
                    target_result.get("2R Benchmark")
                )

                st.write(
                    "Target Quality:",
                    target_result["Target Quality"]
                )

                st.write(
                    "Target Status:",
                    target_result["Target Status"]
                )

                target_results.append({
                    "Stock": symbol,
                    "Entry": round(entry, 2),
                    "Stop": stop,
                    "T1": target_result["T1"],
                    "T1 Source": target_result["T1 Source"],
                    "T1 R:R": target_result["T1 Reward/Risk"],
                    "T2": target_result["T2"],
                    "T2 Source": target_result["T2 Source"],
                    "T2 R:R": target_result["T2 Reward/Risk"],
                    "2R Benchmark": target_result.get("2R Benchmark"),
                    "Quality": target_result["Target Quality"],
                    "Status": target_result["Target Status"]
                })

            except Exception as e:
                st.error(
                    f"{symbol} test failed: {e}"
                )

        if target_results:
            st.markdown("### 📊 Four-Stock Target Comparison")
            st.dataframe(
                pd.DataFrame(target_results),
                use_container_width=True
            )
            st.success(
                "Dynamic target test completed."
            )
