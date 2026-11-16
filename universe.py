
import pandas as pd
import requests
from io import StringIO


def get_nifty200_stocks():

    urls = [
        "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv",
        "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv",
        "https://archives.nseindia.com/content/indices/ind_nifty200list.csv"
    ]

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,text/plain,*/*",
        "Referer": "https://www.nseindia.com/"
    }

    errors = []

    for url in urls:

        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=20
            )

            response.raise_for_status()

            df = pd.read_csv(StringIO(response.text))

            symbol_column = next(
                (
                    col for col in df.columns
                    if str(col).strip().lower() == "symbol"
                ),
                None
            )

            if symbol_column is None:
                raise ValueError("Symbol column not found")

            stocks = (
                df[symbol_column]
                .dropna()
                .astype(str)
                .str.strip()
                .str.upper()
                .unique()
                .tolist()
            )

            stocks = [
                stock for stock in stocks
                if stock and stock != "NAN"
            ]

            if len(stocks) < 180:
                raise ValueError(
                    f"Only {len(stocks)} stocks loaded"
                )

            return stocks

        except Exception as e:
            errors.append(f"{url}: {str(e)}")

    raise RuntimeError(
        "Unable to load Nifty 200 from all sources:\n"
        + "\n".join(errors)
    )
