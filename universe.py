
import pandas as pd
import requests
from io import StringIO


def get_nifty200_stocks():

    url = (
        "https://www.niftyindices.com/"
        "IndexConstituent/ind_nifty200list.csv"
    )

    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://www.niftyindices.com/"
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=30
    )

    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text))

    symbol_column = next(
        (
            col for col in df.columns
            if col.strip().lower() == "symbol"
        ),
        None
    )

    if symbol_column is None:
        raise ValueError(
            "Symbol column not found in Nifty 200 file"
        )

    stocks = (
        df[symbol_column]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    if len(stocks) < 180:
        raise ValueError(
            f"Only {len(stocks)} stocks loaded. "
            "Nifty 200 list may be incomplete."
        )

    return stocks
