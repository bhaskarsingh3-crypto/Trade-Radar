import streamlit as st

@st.cache_data(ttl=86400)
def get_nifty200_stocks():

    # Temporary test list to verify scanner flow
    return [
        "RELIANCE",
        "HDFCBANK",
        "ICICIBANK",
        "INFY",
        "TCS",
        "BHARTIARTL",
        "SBIN",
        "LT",
        "ITC",
        "HINDALCO"
    ]
