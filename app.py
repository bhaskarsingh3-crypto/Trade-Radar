
import streamlit as st

st.set_page_config(
    page_title="Trade Radar",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Trade Radar")
st.subheader("Nifty 200 Swing & Positional Scanner")

st.info("Your personal trading dashboard is being built.")

st.markdown("### Strategy Settings")
st.write("**Supertrend:** 10, 2")
st.write("**RSI:** Above 55")
st.write("**EMA:** 20 and 50")
st.write("**Stochastic RSI:** 14, 14, 3, 3")

st.markdown("### Scanner Modules")
col1, col2 = st.columns(2)

with col1:
    st.success("Weekly Trend Scanner")

with col2:
    st.success("Daily Entry Scanner")

st.markdown("### Signal Dashboard")
st.write("BUY | WATCH | EXIT | AVOID")
st.caption("Version 1.0 – Private scanner. No automatic order placement.")

from kiteconnect import KiteConnect
from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks
from strategy import (
    calculate_indicators,
    convert_daily_to_weekly
)
from supertrend import calculate_supertrend
import trade_signals as signals
import pandas as pd

st.divider()
st.subheader("Zerodha Connection")

api_key = st.secrets["ZERODHA_API_KEY"]
api_secret = st.secrets["ZERODHA_API_SECRET"]
access_token = st.secrets.get("ZERODHA_ACCESS_TOKEN", "")

kite = KiteConnect(api_key=api_key)
request_token = st.query_params.get("request_token")


def show_login_button():
    st.write("Connect your Zerodha account to Trade Radar.")
    st.link_button("Login with Zerodha", kite.login_url())


def process_login():
    try:
        data = kite.generate_session(
            request_token,
            api_secret=api_secret
        )
        st.success("Zerodha login successful!")
        st.write("Your Access Token:")
        st.code(data["access_token"])
        st.info(
            "Copy this token into ZERODHA_ACCESS_TOKEN "
            "in Streamlit Secrets, then save."
        )
    except Exception as e:
        st.error(f"Login failed: {e}")
        show_login_button()


if access_token:
    try:
        kite.set_access_token(access_token)
        kite.profile()
        st.success("Zerodha Connected!")
    except Exception:
        st.warning("Your saved access token is invalid or expired.")
        if request_token:
            process_login()
        else:
            show_login_button()
else:
    if request_token:
        process_login()
    else:
        show_login_button()


st.divider()
st.subheader("Zerodha Data Test")

if st.button("Test HINDALCO Data", key="hindalco_data_test"):
    kite, profile = connect_zerodha()

    if kite:
        try:
            token = get_instrument_token(kite, "HINDALCO")
            if token:
                candles = get_historical_data(
                    kite, token, interval="day", days=10
                )
                df = pd.DataFrame(candles)
                st.success("Market data downloaded successfully!")
                st.dataframe(df.tail(5))
            else:
                st.error("HINDALCO instrument token not found.")
        except Exception as e:
            st.error(f"Data test failed: {e}")


st.divider()
st.subheader("Nifty 200 Stock Universe")
st.write("Universe file loaded from:", __import__("universe").__file__)
import inspect
st.code(inspect.getsource(__import__("universe").get_nifty200_stocks))
if st.button("Load Nifty 200 Stocks"):
    try:
        stocks = get_nifty200_stocks()
        st.success(f"Successfully loaded {len(stocks)} stocks")
        st.write(stocks)
    except Exception as e:
        st.error(f"Unable to load stock list: {e}")


st.divider()
st.subheader("Multi-Stock Zerodha Data Test")

if st.button("Test Multiple Stocks", key="multi_stock_test"):
    kite, profile = connect_zerodha()

    if kite:
        stocks = get_nifty200_stocks()[:3]
        results = []

        for symbol in stocks:
            try:
                token = get_instrument_token(kite, symbol)
                if token:
                    candles = get_historical_data(
                        kite, token, interval="day", days=30
                    )
                    results.append({
                        "Stock": symbol,
                        "Candles": len(candles),
                        "Status": "Success"
                    })
                else:
                    results.append({
                        "Stock": symbol,
                        "Candles": 0,
                        "Status": "Token not found"
                    })
            except Exception as e:
                results.append({
                    "Stock": symbol,
                    "Candles": 0,
                    "Status": str(e)
                })

        st.dataframe(pd.DataFrame(results))


st.divider()
st.subheader("Indicator Calculation Test")

if st.button("Test HINDALCO Indicators", key="indicator_test"):
    kite, profile = connect_zerodha()

    if kite:
        try:
            token = get_instrument_token(kite, "HINDALCO")
            if token:
                candles = get_historical_data(
                    kite, token, interval="day", days=180
                )
                df = pd.DataFrame(candles)
                df = calculate_indicators(df)
                df = calculate_supertrend(df, 10, 2)

                columns = [
                    "date", "close", "EMA20", "EMA50",
                    "RSI", "Stoch_K", "Stoch_D",
                    "Supertrend", "ST_Bullish", "Volume_Avg20"
                ]

                st.success("Indicator calculations completed!")
                st.dataframe(df[columns].tail(10))
        except Exception as e:
            st.error(f"Indicator test failed: {e}")


st.divider()
st.subheader("Weekly Candle Conversion Test")

if st.button("Test HINDALCO Weekly Candles"):
    kite, profile = connect_zerodha()

    if kite:
        try:
            token = get_instrument_token(kite, "HINDALCO")
            if token:
                candles = get_historical_data(
                    kite, token, interval="day", days=180
                )
                df = pd.DataFrame(candles)
                weekly_df = convert_daily_to_weekly(df)

                st.success("Weekly candles created successfully!")
                st.write("Weekly candle count:", len(weekly_df))
                st.dataframe(weekly_df.tail(10))
            else:
                st.error("HINDALCO instrument token not found.")
        except Exception as e:
            st.error(f"Weekly conversion failed: {e}")


st.divider()
st.subheader("Weekly Indicator Test")

if st.button("Test HINDALCO Weekly Indicators"):
    kite, profile = connect_zerodha()

    if kite:
        try:
            token = get_instrument_token(kite, "HINDALCO")
            if token:
                candles = get_historical_data(
                    kite, token, interval="day", days=400
                )
                df = pd.DataFrame(candles)
                weekly_df = convert_daily_to_weekly(df)
                weekly_df = calculate_indicators(weekly_df)
                weekly_df = calculate_supertrend(weekly_df, 10, 2)

                columns = [
                    "date", "close", "EMA20", "EMA50",
                    "RSI", "Stoch_K", "Stoch_D",
                    "Supertrend", "ST_Bullish"
                ]

                st.success("Weekly indicators calculated!")
                st.dataframe(weekly_df[columns].tail(10))
        except Exception as e:
            st.error(f"Weekly indicator test failed: {e}")


st.divider()
st.subheader("Weekly Trend Filter Test")

if st.button("Test HINDALCO Weekly Trend"):
    kite, profile = connect_zerodha()

    if kite:
        try:
            token = get_instrument_token(kite, "HINDALCO")
            if token:
                candles = get_historical_data(
                    kite, token, interval="day", days=400
                )
                df = pd.DataFrame(candles)
                weekly_df = convert_daily_to_weekly(df)
                weekly_df = calculate_indicators(weekly_df)
                weekly_df = calculate_supertrend(weekly_df, 10, 2)

                passed, reasons = signals.check_weekly_trend(weekly_df)

                if passed:
                    st.success("HINDALCO passes the weekly trend filter!")
                else:
                    st.warning("HINDALCO does not pass the weekly trend filter.")

                st.write("**Filter results:**")
                for reason in reasons:
                    st.write("- " + reason)

                st.write("**Latest weekly indicators:**")
                st.dataframe(weekly_df[[
                    "date", "close", "EMA20", "EMA50",
                    "RSI", "ST_Bullish"
                ]].tail(3))
        except Exception as e:
            st.error(f"Weekly trend test failed: {e}")


st.divider()
st.subheader("Daily EMA20 Distance Test")

if st.button("Test HINDALCO Daily EMA20"):
    kite, profile = connect_zerodha()

    if kite:
        try:
            token = get_instrument_token(kite, "HINDALCO")
            if token:
                candles = get_historical_data(
                    kite, token, interval="day", days=180
                )
                df = pd.DataFrame(candles)
                df = calculate_indicators(df)
                df = calculate_supertrend(df, 10, 2)

                status, message = signals.check_daily_ema20_distance(df)

                st.write("**Price:**", round(float(df.iloc[-1]["close"]), 2))
                st.write("**Daily EMA20:**", round(float(df.iloc[-1]["EMA20"]), 2))
                st.write("**Result:**", status)
                st.info(message)
        except Exception as e:
            st.error(f"Daily EMA20 test failed: {e}")


st.divider()
st.subheader("Signals Module Diagnostic")

st.write("Loaded file:", signals.__file__)
st.write(
    "Daily EMA20 function available:",
    hasattr(signals, "check_daily_ema20_distance")
)
st.write(
    "Available signal functions:",
    [name for name in dir(signals) if "daily" in name.lower() or "weekly" in name.lower()]
)

st.divider()


st.divider()


                    rank_score += 15
                    rank_reasons.append("Daily EMA20 above EMA50 +15")

                if price_above_ema20:
                    rank_score += 5
                    rank_reasons.append("Price above Daily EMA20 +5")

                if 0 <= distance <= 3:
                    rank_score += 10
                    rank_reasons.append("Preferred EMA20 entry zone +10")
                elif 3 < distance <= 5:
                    rank_score += 5
                    rank_reasons.append("Acceptable EMA20 distance +5")

                if stoch_cross:
                    rank_score += 15
                    rank_reasons.append("Fresh Stoch RSI bullish crossover +15")

                    if stoch_below_50:
                        rank_score += 5
                        rank_reasons.append("Stoch RSI crossover below 50 +5")

                if daily_st_bullish:
                    rank_score += 5
                    rank_reasons.append("Daily Supertrend bullish +5")

                if ema50_rising:
                    rank_score += 5
                    rank_reasons.append("Daily EMA50 rising +5")

                if volume_ok:
                    rank_score += 5
                    rank_reasons.append("Volume above 20-day average +5")

                # Final signal
                if not weekly_pass and near_qualifier:
                    final_signal = "NEAR QUALIFIER"

                elif not weekly_pass:
                    final_signal = "AVOID"

                elif distance > 5:
                    final_signal = "EXTENDED - WAIT FOR PULLBACK"

                elif not daily_trend:
                    final_signal = "WAIT - DAILY EMA TREND"

                elif not price_above_ema20:
                    final_signal = "WAIT - EMA20 RECOVERY"

                elif stoch_overbought:
                    final_signal = "WAIT - MOMENTUM COOLING"

                elif distance < 0:
                    final_signal = "WAIT"

                elif stoch_cross and distance <= 3:
                    final_signal = "BUY"

                else:
                    final_signal = "STRONG WATCH"

                
                
                
                
                 # Entry readiness

                 if not weekly_pass:
                  entry_readiness = "WAIT - WEEKLY TREND"

                   elif not daily_trend:
                    entry_readiness = "WAIT - DAILY TREND"

                   elif distance > 4:
                    entry_readiness = "EXTENDED"

                 belif not price_above_ema20:
                 entry_readiness = "PULLBACK WATCH"

elif stoch_overbought:
    entry_readiness = "WAIT - COOLING"

elif stoch_cross:
    entry_readiness = "READY"

elif stoch_k > stoch_d and stoch_k > previous_stoch_k:
    entry_readiness = "EARLY WATCH - POSITIVE MOMENTUM"

elif stoch_k < stoch_d and stoch_k > previous_stoch_k:
    entry_readiness = "EARLY WATCH - RECOVERING"

else:
    entry_readiness = "WAIT - MOMENTUM"


            
                    

                
                    

            
                    

                
                    

                
                    

                
                    

                
            


                results.append({
                    "Rank Score": rank_score,
                    "Stock": symbol,
                    "Signal": final_signal,
                    "Entry Readiness": entry_readiness,
                    
                    "Entry Trigger": round(entry_trigger, 2) if entry_trigger is not None else "-",
                    "Stop-Loss": round(stop_loss, 2) if stop_loss is not None else "-",
                    "Target (2:1)": round(target, 2) if target is not None else "-",
                    "Quantity": quantity,
                    "Capital Required": capital_required,
                    "Planned Risk": planned_risk,

                    "Rank Explanation": (
                        "; ".join(rank_reasons)
                        if rank_reasons
                        else "Few conditions currently satisfied"
                    ),
                    "Weekly": "PASS" if weekly_pass else "FAIL",
                    "Weekly EMA20": round(weekly_ema20, 2),
                    "Weekly EMA50": round(weekly_ema50, 2),
                    "Weekly RSI": round(
                        float(weekly_latest["RSI"]), 2
                    ),
                    "Weekly ST": (
                        "Bullish" if weekly_st_bullish else "Bearish"
                    ),
                    "Daily EMA Trend": (
                        "Bullish" if daily_trend else "Bearish"
                    ),
                    "Daily EMA50 Rising": (
                        "YES" if ema50_rising else "NO"
                    ),
                    "Daily ST": (
                        "Bullish" if daily_st_bullish else "Bearish"
                    ),
                    "EMA20 Distance %": round(distance, 2),
                    "Stoch RSI K": round(stoch_value, 2),
                    "Stoch Crossover": (
                        "YES" if stoch_cross else "NO"
                    ),
                    "Volume Confirmation": (
                        "PASS" if volume_ok else "WAIT"
                    ),
                    "Price": round(price, 2),
                    "Daily RSI": round(float(latest["RSI"]), 1)
                })

            except Exception as e:
                
                # Trade Setup Plan
                entry_trigger = None
                stop_loss = None
                target = None
                quantity = 0
                capital_required = 0
                planned_risk = 0

                if entry_readiness == "READY":

                    entry_trigger = round(
                        float(latest["high"]) * 1.001, 2
                    )

                    swing_low = float(
                        daily_df["low"].tail(10).min()
                    )

                    atr_value = float(latest["ATR"])

                    stop_loss = round(
                        swing_low - (0.5 * atr_value), 2
                    )

                    risk_per_share = entry_trigger - stop_loss

                    if risk_per_share > 0:

                        quantity = int(3000 / risk_per_share)

                        if quantity > 0:
                            target = round(
                                entry_trigger + (2 * risk_per_share), 2
                            )

                            capital_required = round(
                                quantity * entry_trigger, 2
                            )

                            planned_risk = round(
                                quantity * risk_per_share, 2
                            )

                results.append({
                    "Rank Score": 0,
                    "Stock": symbol,
                    "Signal": "ERROR",
                    "Rank Explanation": "Scan failed",
                    "Weekly": "-",
                    "Weekly EMA20": "-",
                    "Weekly EMA50": "-",
                    "Weekly RSI": "-",
                    "Weekly ST": "-",
                    "Daily EMA Trend": "-",
                    "Daily EMA50 Rising": "-",
                    "Daily ST": "-",
                    "EMA20 Distance %": "-",
                    "Stoch RSI K": "-",
                    "Stoch Crossover": "-",
                    "Volume Confirmation": "-",
                    "Price": "-",
                    "Daily RSI": "-",
                    "Reason": str(e)
                })

            progress.progress((i + 1) / len(stocks))

        status_text.success("Combined scan completed!")

        results = sorted(
            results,
            key=lambda x: x["Rank Score"],
            reverse=True
        )

        st.dataframe(
            pd.DataFrame(results),
            use_container_width=True
        )

             
st.subheader("Combined 200-Stock Scanner")

if st.button("Run Combined Scanner", key="combined_scanner"):

    kite, profile = connect_zerodha()

    if kite:
        stocks = get_nifty200_stocks()
        results = []

        progress = st.progress(0)
        status_text = st.empty()

        for i, symbol in enumerate(stocks):

            status_text.write(
                f"Scanning {symbol} ({i + 1}/{len(stocks)})"
            )

            try:
                token = get_instrument_token(kite, symbol)

                if not token:
                    raise ValueError("Instrument token not found")

                candles = get_historical_data(
                    kite, token, interval="day", days=400
                )

                daily_df = pd.DataFrame(candles)
                daily_df = daily_df.sort_values("date")
                daily_df["date"] = pd.to_datetime(daily_df["date"])

                today_ist = pd.Timestamp.now(
                    tz="Asia/Kolkata"
                ).date()

                daily_df = daily_df[
                    daily_df["date"].dt.date < today_ist
                ]

                daily_df = calculate_indicators(daily_df)
                daily_df = calculate_supertrend(
                    daily_df, 10, 2
                )

                weekly_df = convert_daily_to_weekly(daily_df)
                weekly_df = calculate_indicators(weekly_df)
                weekly_df = calculate_supertrend(
                    weekly_df, 10, 2
                )

                if len(daily_df) < 60 or len(weekly_df) < 30:
                    raise ValueError("Insufficient historical data")

                latest = daily_df.iloc[-1]
                previous = daily_df.iloc[-2]
                five_days_ago = daily_df.iloc[-6]
                weekly_latest = weekly_df.iloc[-1]

                price = float(latest["close"])
                daily_ema20 = float(latest["EMA20"])
                daily_ema50 = float(latest["EMA50"])

                weekly_ema20 = float(weekly_latest["EMA20"])
                weekly_ema50 = float(weekly_latest["EMA50"])
                weekly_rsi = float(weekly_latest["RSI"])

                daily_st_bullish = bool(latest["ST_Bullish"])
                weekly_st_bullish = bool(weekly_latest["ST_Bullish"])

                # WEEKLY TREND
                weekly_pass = (
                    weekly_ema20 > weekly_ema50
                    and weekly_st_bullish
                    and weekly_rsi > 50
                )

                near_qualifier = (
                    weekly_ema20 > weekly_ema50
                    and weekly_st_bullish
                    and 45 <= weekly_rsi <= 50
                )

                # DAILY TREND
                daily_trend = daily_ema20 > daily_ema50
                price_above_ema20 = price > daily_ema20

                distance = (
                    (price - daily_ema20) / daily_ema20
                ) * 100

                ema50_rising = (
                    latest["EMA50"] > five_days_ago["EMA50"]
                )

                # STOCH RSI - FLEXIBLE MOMENTUM
                stoch_k = float(latest["Stoch_K"])
                stoch_d = float(latest["Stoch_D"])

                previous_stoch_k = float(previous["Stoch_K"])
                previous_stoch_d = float(previous["Stoch_D"])

                stoch_cross = (
                    previous_stoch_k <= previous_stoch_d
                    and stoch_k > stoch_d
                )

                stoch_strong = stoch_cross and stoch_k < 80

                stoch_positive = (
                    stoch_k > stoch_d
                    and stoch_k > previous_stoch_k
                    and stoch_d > previous_stoch_d
                )

                stoch_recovering = (
                    stoch_k < stoch_d
                    and stoch_k > previous_stoch_k
                )

                stoch_overbought = stoch_k >= 80

                if stoch_strong:
                    stoch_momentum = "STRONG MOMENTUM"
                elif stoch_positive:
                    stoch_momentum = "POSITIVE MOMENTUM"
                elif stoch_recovering:
                    stoch_momentum = "RECOVERING"
                else:
                    stoch_momentum = "WEAK MOMENTUM"

                # VOLUME
                volume_ok = (
                    latest["volume"] > latest["Volume_Avg20"]
                )

                # RESISTANCE DETECTION
                entry_trigger = round(
                    float(latest["high"]) * 1.001, 2
                )

                resistance_candidates = []

                recent_daily = daily_df.tail(120).reset_index(drop=True)

                for j in range(2, len(recent_daily) - 2):

                    high_value = float(recent_daily.iloc[j]["high"])

                    nearby_highs = recent_daily["high"].iloc[
                        j - 2:j + 3
                    ]

                    if (
                        high_value >= float(nearby_highs.max())
                        and high_value > entry_trigger
                    ):
                        resistance_candidates.append(high_value)

                recent_weekly = weekly_df.tail(52).reset_index(drop=True)

                for j in range(1, len(recent_weekly) - 1):

                    high_value = float(recent_weekly.iloc[j]["high"])

                    nearby_highs = recent_weekly["high"].iloc[
                        j - 1:j + 2
                    ]

                    if (
                        high_value >= float(nearby_highs.max())
                        and high_value > entry_trigger
                    ):
                        resistance_candidates.append(high_value)

                if resistance_candidates:
                    next_resistance = min(resistance_candidates)

                    resistance_upside = (
                        (next_resistance - entry_trigger)
                        / entry_trigger
                    ) * 100

                    resistance_upside = round(
                        resistance_upside, 2
                    )

                    if resistance_upside >= 8:
                        resistance_status = "EXCELLENT ROOM"
                    elif resistance_upside >= 5:
                        resistance_status = "GOOD ROOM"
                    elif resistance_upside >= 3:
                        resistance_status = "LIMITED ROOM"
                    else:
                        resistance_status = "VERY LIMITED ROOM"

                else:
                    next_resistance = None
                    resistance_upside = None
                    resistance_status = "NO RESISTANCE DETECTED"

                # RANKING
                rank_score = 0
                rank_reasons = []

                if weekly_pass:
                    rank_score += 40
                    rank_reasons.append("Weekly trend +40")
                elif near_qualifier:
                    rank_score += 20
                    rank_reasons.append("Near weekly qualification +20")

                if daily_trend:
                    rank_score += 15
                    rank_reasons.append("Daily EMA trend +15")

                if price_above_ema20:
                    rank_score += 5
                    rank_reasons.append("Price above EMA20 +5")

                if 0 <= distance <= 4:
                    rank_score += 10
                    rank_reasons.append("EMA20 entry zone +10")
                elif 4 < distance <= 5:
                    rank_score += 5
                    rank_reasons.append("Acceptable distance +5")

                if stoch_strong:
                    rank_score += 15
                    rank_reasons.append("Strong Stoch momentum +15")
                elif stoch_positive:
                    rank_score += 10
                    rank_reasons.append("Positive Stoch momentum +10")
                elif stoch_recovering:
                    rank_score += 5
                    rank_reasons.append("Recovering Stoch momentum +5")

                if daily_st_bullish:
                    rank_score += 5
                    rank_reasons.append("Daily Supertrend +5")

                if ema50_rising:
                    rank_score += 5
                    rank_reasons.append("EMA50 rising +5")

                if volume_ok:
                    rank_score += 5
                    rank_reasons.append("Volume confirmation +5")

                if resistance_upside is not None:
                    if resistance_upside >= 8:
                        rank_score += 5
                        rank_reasons.append("Excellent resistance room +5")
                    elif resistance_upside >= 5:
                        rank_score += 3
                        rank_reasons.append("Good resistance room +3")

                # ENTRY READINESS
                if not weekly_pass:
                    entry_readiness = "WAIT - WEEKLY TREND"

                elif not daily_trend:
                    entry_readiness = "WAIT - DAILY TREND"

                elif distance > 4:
                    entry_readiness = "EXTENDED"

                elif distance < -2:
                    entry_readiness = "WAIT - PRICE"

                elif not price_above_ema20:
                    entry_readiness = "PULLBACK WATCH"

                elif stoch_overbought:
                    entry_readiness = "WAIT - COOLING"

                elif (
                    resistance_upside is not None
                    and resistance_upside < 3
                ):
                    entry_readiness = "WAIT - RESISTANCE"

                elif stoch_strong or stoch_positive:
                    entry_readiness = "READY"

                elif stoch_recovering:
                    entry_readiness = "EARLY WATCH - RECOVERING"

                else:
                    entry_readiness = "EARLY WATCH - MOMENTUM"

                # FINAL SIGNAL
                if not weekly_pass and near_qualifier:
                    final_signal = "NEAR QUALIFIER"

                elif not weekly_pass:
                    final_signal = "AVOID"

                elif not daily_trend:
                    final_signal = "WAIT - DAILY TREND"

                elif distance > 4:
                    final_signal = "EXTENDED"

                elif distance < -2:
                    final_signal = "WAIT - PRICE"

                elif not price_above_ema20:
                    final_signal = "PULLBACK WATCH"

                elif stoch_overbought:
                    final_signal = "WAIT - COOLING"

                elif (
                    resistance_upside is not None
                    and resistance_upside < 3
                ):
                    final_signal = "WAIT - RESISTANCE"

                elif stoch_strong or stoch_positive:
                    final_signal = "BUY"

                else:
                    final_signal = "STRONG WATCH"

                # TRADE SETUP PLAN
                stop_loss = None
                target = None
                quantity = 0
                capital_required = 0
                planned_risk = 0

                if final_signal == "BUY":

                    swing_low = float(
                        daily_df["low"].tail(10).min()
                    )

                    atr_value = float(latest["ATR"])

                    stop_loss = round(
                        swing_low - (0.5 * atr_value), 2
                    )

                    risk_per_share = entry_trigger - stop_loss

                    if risk_per_share > 0:

                        quantity = int(3000 / risk_per_share)

                        if quantity > 0:

                            target = round(
                                entry_trigger + (2 * risk_per_share), 2
                            )

                            capital_required = round(
                                quantity * entry_trigger, 2
                            )

                            planned_risk = round(
                                quantity * risk_per_share, 2
                            )

                # SAVE RESULT
                results.append({

                    "Rank Score": rank_score,
                    "Stock": symbol,
                    "Signal": final_signal,
                    "Entry Readiness": entry_readiness,

                    "Entry Trigger": entry_trigger,
                    "Stop-Loss": (
                        stop_loss if stop_loss is not None else "-"
                    ),
                    "Target (2:1)": (
                        target if target is not None else "-"
                    ),
                    "Quantity": quantity,
                    "Capital Required": capital_required,
                    "Planned Risk": planned_risk,

                    "Next Resistance": (
                        round(next_resistance, 2)
                        if next_resistance is not None else "-"
                    ),
                    "Resistance Upside %": (
                        resistance_upside
                        if resistance_upside is not None else "-"
                    ),
                    "Resistance Status": resistance_status,

                    "Stoch Momentum": stoch_momentum,

                    "Rank Explanation": (
                        "; ".join(rank_reasons)
                        if rank_reasons
                        else "Few conditions satisfied"
                    ),

                    "Weekly": "PASS" if weekly_pass else "FAIL",
                    "Weekly EMA20": round(weekly_ema20, 2),
                    "Weekly EMA50": round(weekly_ema50, 2),
                    "Weekly RSI": round(weekly_rsi, 2),
                    "Weekly ST": (
                        "Bullish" if weekly_st_bullish else "Bearish"
                    ),

                    "Daily EMA Trend": (
                        "Bullish" if daily_trend else "Bearish"
                    ),
                    "Daily EMA50 Rising": (
                        "YES" if ema50_rising else "NO"
                    ),
                    "Daily ST": (
                        "Bullish" if daily_st_bullish else "Bearish"
                    ),

                    "EMA20 Distance %": round(distance, 2),
                    "Stoch RSI K": round(stoch_k, 2),
                    "Stoch RSI D": round(stoch_d, 2),
                    "Stoch Crossover": (
                        "YES" if stoch_cross else "NO"
                    ),

                    "Volume Confirmation": (
                        "PASS" if volume_ok else "WAIT"
                    ),

                    "Price": round(price, 2),
                    "Daily RSI": round(float(latest["RSI"]), 1)
                })

            except Exception as e:

                results.append({
                    "Rank Score": 0,
                    "Stock": symbol,
                    "Signal": "ERROR",
                    "Entry Readiness": "ERROR",
                    "Rank Explanation": "Scan failed",
                    "Reason": str(e)
                })

            progress.progress((i + 1) / len(stocks))

        status_text.success("Combined 200-stock scan completed!")

        results = sorted(
            results,
            key=lambda x: x["Rank Score"],
            reverse=True
        )

        results_df = pd.DataFrame(results)

        st.success(
            f"Scanned {len(results)} stocks successfully or with errors."
        )

        st.dataframe(
            results_df,
            use_container_width=True
        )
   
