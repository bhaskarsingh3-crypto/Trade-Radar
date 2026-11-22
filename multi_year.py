

import pandas as pd


def calculate_multi_year_levels(monthly_df):

    if monthly_df is None or monthly_df.empty:
        return {}

    df = monthly_df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    periods = {
        "1 Year": 12,
        "2 Years": 24,
        "3 Years": 36,
        "5 Years": 60
    }

    latest = df.iloc[-1]

    results = {
        "Latest Monthly Close": float(latest["close"]),
        "Latest Monthly Date": latest["date"]
    }

    for label, months in periods.items():

        if len(df) <= months:
            results[label + " Resistance"] = None
            results[label + " Status"] = "INSUFFICIENT HISTORY"
            continue

        previous_months = df.iloc[-(months + 1):-1]

        resistance = float(previous_months["high"].max())
        current_close = float(latest["close"])

        results[label + " Resistance"] = resistance

        if current_close > resistance:
            status = "BREAKOUT CONFIRMED"

        elif current_close >= resistance * 0.95:
            status = "APPROACHING RESISTANCE"

        else:
            status = "BELOW RESISTANCE"

        results[label + " Status"] = status

    return results
    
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

    average_volume = float(
        df.iloc[-21:-1]["volume"].mean()
    )

    current_volume = float(latest["volume"])

    if weekly_close > resistance:

        if current_volume > average_volume:
            return "WEEKLY BREAKOUT CONFIRMED"

        return "BREAKOUT - VOLUME WEAK"

    if (
        previous["close"] > resistance
        and latest["low"] <= resistance * 1.02
        and weekly_close >= resistance
    ):
        return "BREAKOUT RETEST"

    return "WEEKLY CONFIRMATION PENDING"

