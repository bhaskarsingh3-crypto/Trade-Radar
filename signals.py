
def generate_signal(daily, weekly):
    """
    daily and weekly must contain calculated indicators.
    Uses the latest completed candles only.
    """

    d = daily.iloc[-1]
    w = weekly.iloc[-1]

    reasons = []

    # Weekly trend filter
    weekly_trend = (
        w["EMA20"] > w["EMA50"]
        and w["ST_Bullish"]
        and 55 <= w["RSI"] <= 75
    )

    # Daily trend conditions
    daily_trend = (
        d["close"] > d["EMA20"]
        and d["EMA20"] > d["EMA50"]
        and d["ST_Bullish"]
        and d["RSI"] > 55
    )

    # Stochastic RSI confirmation
    momentum = (
        d["Stoch_K"] > d["Stoch_D"]
    )

    if weekly_trend:
        reasons.append("Weekly trend is bullish")

    if daily_trend:
        reasons.append("Daily trend is bullish")

    if momentum:
        reasons.append("Stochastic RSI is positive")

    if weekly_trend and daily_trend and momentum:
        signal = "BUY"
    elif weekly_trend and daily_trend:
        signal = "WATCH"
    elif not d["ST_Bullish"] or d["RSI"] < 45:
        signal = "EXIT"
    else:
        signal = "AVOID"

    return {
        "signal": signal,
        "price": round(float(d["close"]), 2),
        "rsi": round(float(d["RSI"]), 2),
        "ema20": round(float(d["EMA20"]), 2),
        "ema50": round(float(d["EMA50"]), 2),
        "reasons": reasons
    }
def check_weekly_trend(weekly):
    if len(weekly) < 1:
        return False, ["Insufficient weekly data"]

    w = weekly.iloc[-1]

    conditions = {
        "Weekly EMA20 above EMA50": w["EMA20"] > w["EMA50"],
        "Weekly Supertrend bullish": bool(w["ST_Bullish"]),
        "Weekly RSI between 55 and 75": 55 <= w["RSI"] <= 75
    }

    reasons = [
        name for name, passed in conditions.items() if passed
    ]

    failed = [
        name for name, passed in conditions.items() if not passed
    ]

    return all(conditions.values()), reasons + [
        "Failed: " + name for name in failed

        def check_daily_ema20_distance(daily):
    if len(daily) < 1:
        return "AVOID", "Insufficient daily data"

    d = daily.iloc[-1]

    price = float(d["close"])
    ema20 = float(d["EMA20"])

    if pd.isna(price) or pd.isna(ema20) or ema20 <= 0:
        return "AVOID", "Invalid price or EMA20"

    distance = ((price - ema20) / ema20) * 100

    if distance < 0:
        return "WAIT", f"Price is {abs(distance):.2f}% below EMA20"

    elif distance <= 3:
        return "PREFERRED", f"Price is {distance:.2f}% above EMA20"

    elif distance <= 5:
        return "ACCEPTABLE", f"Price is {distance:.2f}% above EMA20"

    else:
        return "AVOID", f"Price is {distance:.2f}% above EMA20"
    ]
