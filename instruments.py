
import pandas as pd
import streamlit as st


@st.cache_data(ttl=3600)
def load_nse_instruments(_kite):
    instruments = _kite.instruments("NSE")
    df = pd.DataFrame(instruments)

    return df[[
        "tradingsymbol",
        "instrument_token",
        "name",
        "exchange"
    ]]


def get_instrument_token(kite, symbol):
    instruments = load_nse_instruments(kite)

    match = instruments[
        instruments["tradingsymbol"] == symbol.upper()
    ]

    if match.empty:
        return None

    return int(match.iloc[0]["instrument_token"])
from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
import pandas as pd

st.divider()
st.subheader("Zerodha Data Test")

if st.button("Test HINDALCO Data"):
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
