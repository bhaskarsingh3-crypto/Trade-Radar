import pandas as pd
import streamlit as st

@st.cache_data(ttl=86400)
def get_nifty200_stocks():
    url = "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"

    df = pd.read_csv(url)

    return sorted(df["Symbol"].dropna().unique().tolist())
