def convert_daily_to_weekly(df):
    from datetime import date, timedelta

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    # Exclude today's possibly incomplete daily candle
    today = date.today()
    df = df[df["date"].dt.date < today]

    df = df.set_index("date")

    weekly = df.resample("W-FRI").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    })

    weekly = weekly.dropna().reset_index()

    # Exclude the current incomplete trading week
    if today.weekday() < 5:
        current_friday = today + timedelta(
            days=4 - today.weekday()
        )

        weekly = weekly[
            weekly["date"] < pd.Timestamp(current_friday)
        ]

    return weekly
