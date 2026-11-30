
import os
import streamlit as st
from kiteconnect import KiteConnect


def connect_zerodha():
    try:
        api_key = os.getenv("ZERODHA_API_KEY")
        access_token = os.getenv("ZERODHA_ACCESS_TOKEN")

        if not api_key or not access_token:
            try:
                api_key = st.secrets["ZERODHA_API_KEY"]
                access_token = st.secrets["ZERODHA_ACCESS_TOKEN"]
            except Exception:
                raise ValueError(
                    "Zerodha credentials are not configured."
                )

        kite = KiteConnect(api_key=api_key)
        kite.set_access_token(access_token)

        profile = kite.profile()

        return kite, profile

    except Exception as e:
        print(f"ZERODHA CONNECTION ERROR: {e}")
        return None, None


def get_historical_data(
    kite,
    instrument_token,
    interval="day",
    days=180
):
    from datetime import date, timedelta

    end_date = date.today()
    start_date = end_date - timedelta(days=days)

    candles = kite.historical_data(
        instrument_token,
        start_date,
        end_date,
        interval
    )

    return candles


def get_live_prices(kite, symbols):
    """
    Fetch live NSE prices separately.
    These prices must only be used for dashboard display,
    not for technical indicators or trading signals.
    """

    live_prices = {}

    instruments = [
        f"NSE:{str(symbol).upper()}"
        for symbol in symbols
        if symbol
    ]

    # Fetch in batches to stay within Kite's quote limits.
    for start in range(0, len(instruments), 200):
        batch = instruments[start:start + 200]

        try:
            quotes = kite.ltp(*batch)

            for instrument, quote in quotes.items():
                symbol = instrument.split(":", 1)[-1]
                live_prices[symbol] = round(
                    float(quote["last_price"]), 2
                )

        except Exception as e:
            print(f"LIVE PRICE FETCH ERROR: {e}")

    return live_prices
