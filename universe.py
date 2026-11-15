import pandas as pd
import streamlit as st
import requests
from io import StringIO


@st.cache_data(ttl=86400)
def get_nifty200_stocks():

    url = "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=10
    )

    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text))

    if "Symbol" not in df.columns:
        raise ValueError("Nifty 200 symbol column not found")

    stocks = sorted(
        df["Symbol"].dropna().unique().tolist()
    )

    if len(stocks) < 150:
        raise ValueError("Incomplete Nifty 200 stock list")

    return stocks
