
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
        st.error(f"Zerodha connection failed: {e}")
        return None, None


def get_historical_data(kite, instrument_token, interval="day",
                        days=180):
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
