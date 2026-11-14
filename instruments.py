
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
