
import streamlit as st
from kiteconnect import KiteConnect


def connect_zerodha():
    try:
        api_key = st.secrets["ZERODHA_API_KEY"]
        access_token = st.secrets["ZERODHA_ACCESS_TOKEN"]

        kite = KiteConnect(api_key=api_key)
        kite.set_access_token(access_token)

        # Verify the connection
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
