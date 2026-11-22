

import pandas as pd



def calculate_multi_year_levels(monthly_df, daily_df=None):

    if monthly_df is None or monthly_df.empty:
        return {}

    df = monthly_df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    latest = df.iloc[-1]
    monthly_close = float(latest["close"])

    daily_close = None

    if daily_df is not None and not daily_df.empty:

        daily = daily_df.copy()
        daily["date"] = pd.to_datetime(daily["date"])

        today = pd.Timestamp.now(
            tz="Asia/Kolkata"
        ).date()

        daily = daily[
            daily["date"].dt.date < today
        ].sort_values("date")

        if not daily.empty:
            daily_close = float(daily.iloc[-1]["close"])

    if daily_close is None:
        daily_close = monthly_close

    periods = {
        "1 Year": 12,
        "2 Years": 24,
        "3 Years": 36,
        "5 Years": 60
    }

    results = {
        "Latest Monthly Close": monthly_close,
        "Latest Daily Close": daily_close,
        "Latest Monthly Date": latest["date"]
    }

    for label, months in periods.items():

        if len(df) <= months:
            results[label + " Resistance"] = None
            results[label + " Status"] = "INSUFFICIENT HISTORY"
            continue

        previous_months = df.iloc[-(months + 1):-1]

        resistance = float(previous_months["high"].max())

        results[label + " Resistance"] = resistance

        if monthly_close > resistance:
            status = "BREAKOUT CONFIRMED"

        elif daily_close > resistance:
            status = "DAILY BREAKOUT - MONTHLY CONFIRMATION PENDING"

        elif daily_close >= resistance * 0.95:
            status = "APPROACHING RESISTANCE"

        else:
            status = "BELOW RESISTANCE"

        results[label + " Status"] = status

    return results

    


def convert_daily_to_completed_weekly(daily_df):

    from datetime import timedelta

    if daily_df is None or daily_df.empty:
        return pd.DataFrame()

    df = daily_df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).date()

    days_since_friday = (today.weekday() - 4) % 7

    last_completed_friday = today - timedelta(
        days=days_since_friday
    )

    # If today is Friday, this week's candle is incomplete
    if today.weekday() == 4:
        last_completed_friday -= timedelta(days=7)

    df = df.set_index("date")

    weekly = df.resample("W-FRI").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    })

    weekly = weekly.dropna().reset_index()

    weekly = weekly[
        weekly["date"].dt.date <= last_completed_friday
    ].copy()

    return weekly


def confirm_weekly_breakout(weekly_df, resistance):

def confirm_weekly_breakout(weekly_df, resistance):

    if weekly_df is None or weekly_df.empty:
        return "NO WEEKLY DATA"

    if resistance is None:
        return "NO RESISTANCE LEVEL"

    df = weekly_df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) < 21:
        return "INSUFFICIENT WEEKLY HISTORY"

    latest = df.iloc[-1]
    previous = df.iloc[-2]

    weekly_close = float(latest["close"])
    weekly_low = float(latest["low"])

    average_volume = float(
        df.iloc[-21:-1]["volume"].mean()
    )

    current_volume = float(latest["volume"])

    # Fresh breakout above resistance
    if (
        float(previous["close"]) <= resistance
        and weekly_close > resistance
    ):

        if current_volume > average_volume:
            return "FRESH BREAKOUT - VOLUME CONFIRMED"

        return "FRESH BREAKOUT - VOLUME WEAK"

    # Retest: previous week closed above resistance
    # current week tested the level and held above it
    if (
        float(previous["close"]) > resistance
        and weekly_low <= resistance * 1.02
        and weekly_close >= resistance
    ):
        return "BREAKOUT RETEST - SUPPORT HELD"

    # Price remains above resistance but is not a fresh breakout
    if weekly_close > resistance:
        return "ABOVE RESISTANCE - HOLDING"

    return "WEEKLY CONFIRMATION PENDING"



    
def assess_daily_entry(daily_df, resistance):

    if daily_df is None or daily_df.empty:
        return {"Entry Status": "NO DAILY DATA"}

    df = daily_df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Exclude today's incomplete candle
    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).date()

    df = df[df["date"].dt.date < today].copy()

    if len(df) < 50:
        return {"Entry Status": "INSUFFICIENT HISTORY"}

    df["EMA20"] = df["close"].ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = df["close"].ewm(
        span=50, adjust=False
    ).mean()

    latest = df.iloc[-1]

    close = float(latest["close"])
    ema20 = float(latest["EMA20"])
    ema50 = float(latest["EMA50"])

    distance_from_ema20 = (
        (close - ema20) / ema20
    ) * 100

    if resistance is not None and close > resistance:

        if distance_from_ema20 > 5:
            status = "BREAKOUT - TOO EXTENDED"

        else:
            status = "BREAKOUT - ENTRY WATCH"

    elif (
        distance_from_ema20 >= 0
        and distance_from_ema20 <= 2
        and close > ema50
    ):
        status = "EMA20 PULLBACK WATCH"

    else:
        status = "WAIT FOR ENTRY"

    return {
        "Entry Status": status,
        "Daily Close": round(close, 2),
        "EMA20": round(ema20, 2),
        "EMA50": round(ema50, 2),
        "Distance from EMA20 %": round(
            distance_from_ema20, 2
        )
    }


