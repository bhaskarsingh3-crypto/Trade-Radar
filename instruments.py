
import pandas as pd
import streamlit as st


@st.cache_data(ttl=3600)
def load_nse_instruments(_kite):

    instruments = _kite.instruments("NSE")

    df = pd.DataFrame(instruments)

    required = [
        "tradingsymbol",
        "instrument_token",
        "name",
        "exchange"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Instrument master missing columns: "
            + ", ".join(missing)
        )

    df = df[required].copy()

    df["tradingsymbol"] = (
        df["tradingsymbol"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    return df


def get_instrument_token(kite, symbol):

    if not symbol:
        return None

    symbol = str(symbol).strip().upper()

    # Accept both MAHABANK and NSE:MAHABANK.

    if ":" in symbol:
        exchange, symbol = symbol.split(":", 1)

        if exchange != "NSE":
            return None

    instruments = load_nse_instruments(kite)

    match = instruments[
        instruments["tradingsymbol"] == symbol
    ]

    if match.empty:
        return None

    token = pd.to_numeric(
        match.iloc[0]["instrument_token"],
        errors="coerce"
    )

    if pd.isna(token):
        return None

    return int(token)


def search_nse_symbol(kite, query):

    if not query:
        return pd.DataFrame()

    query = str(query).strip().upper()

    if ":" in query:
        query = query.split(":", 1)[1]

    instruments = load_nse_instruments(kite)

    return instruments[
        instruments["tradingsymbol"].str.contains(
            query,
            regex=False,
            na=False
        )
        |
        instruments["name"].astype(str).str.upper().str.contains(
            query,
            regex=False,
            na=False
        )
    ].head(20)
