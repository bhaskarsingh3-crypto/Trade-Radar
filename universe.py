
import pandas as pd
import requests
from io import StringIO


# Alternative API using NSE-sourced index constituents
NIFTY200_API = (
    "https://api.dharun.dev/v1/indices/nifty-200"
)


def clean_symbols(symbols):

    stocks = [
        str(symbol).strip().upper()
        for symbol in symbols
        if symbol
    ]

    stocks = list(dict.fromkeys(stocks))

    if len(stocks) < 180:
        raise ValueError(
            f"Insufficient Nifty 200 stocks: {len(stocks)}"
        )

    return stocks


def get_nifty200_from_api():

    response = requests.get(
        NIFTY200_API,
        headers={"User-Agent": "TradeRadar/1.0"},
        timeout=20
    )

    response.raise_for_status()

    body = response.json()

    members = body.get("data", {}).get("members", [])

    if not members:
        raise ValueError(
            "Nifty 200 API returned no constituents"
        )

    symbols = [
        member.get("symbol")
        for member in members
        if member.get("symbol")
    ]

    return clean_symbols(symbols)


def get_nifty200_from_csv(url):

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,text/plain,*/*",
        "Referer": "https://www.nseindia.com/"
    }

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

    return clean_symbols(df[symbol_column].dropna())


def get_nifty200_stocks():

    errors = []

    # Try the alternative API first.
    try:
        stocks = get_nifty200_from_api()
        print(
            f"Nifty 200 loaded from alternative API: "
            f"{len(stocks)} stocks"
        )
        return stocks

    except Exception as e:
        errors.append(f"Alternative API: {str(e)}")

    # Retain all three original official sources.
    urls = [
        "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv",
        "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv",
        "https://archives.nseindia.com/content/indices/ind_nifty200list.csv"
    ]

    for url in urls:

        try:
            stocks = get_nifty200_from_csv(url)

            print(
                f"Nifty 200 loaded from {url}: "
                f"{len(stocks)} stocks"
            )

            return stocks

        except Exception as e:
            errors.append(f"{url}: {str(e)}")

    raise RuntimeError(
        "Unable to load Nifty 200 from all sources:\n"
        + "\n".join(errors)
    )


# Official Nifty 500 constituents; kept separate from the Nifty 200 loader.
def get_nifty500_stocks():
    url = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "text/csv,text/plain,*/*", "Referer": "https://www.niftyindices.com/"}
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.text))
    col = next((c for c in df.columns if str(c).strip().lower() == "symbol"), None)
    if col is None:
        raise ValueError("Nifty 500 constituent CSV has no Symbol column")
    symbols = list(dict.fromkeys(str(v).strip().upper() for v in df[col].dropna() if str(v).strip()))
    if len(symbols) < 450:
        raise ValueError(f"Insufficient Nifty 500 constituents: {len(symbols)}")
    return symbols


def get_long_term_stocks(universe="Nifty 500"):
    choice = str(universe).strip().upper()
    if choice == "NIFTY 200":
        return get_nifty200_stocks()
    if choice == "NIFTY 500":
        return get_nifty500_stocks()
    raise ValueError(f"Unsupported Long-Term universe: {universe}")
