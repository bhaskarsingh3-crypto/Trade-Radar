
import os
import math
import logging
from datetime import date, datetime, timedelta

import streamlit as st
from kiteconnect import KiteConnect


# ==========================================
# SHARED ZERODHA DATA LAYER
# Historical candle validation
# Does not change trading strategy rules.
# ==========================================

logger = logging.getLogger("zerodha_data")

# A gap greater than this is flagged as a data boundary.
MAX_GAP_DAYS = 7


def connect_zerodha():
    try:
        api_key = os.getenv("ZERODHA_API_KEY")
        access_token = os.getenv("ZERODHA_ACCESS_TOKEN")

        if not api_key or not access_token:
            try:
                api_key = st.secrets["ZERODHA_API_KEY"]
                access_token = st.secrets["ZERODHA_ACCESS_TOKEN"]
            except Exception:
                raise ValueError(
                    "Zerodha credentials are not configured."
                )

        kite = KiteConnect(api_key=api_key)
        kite.set_access_token(access_token)

        profile = kite.profile()

        return kite, profile

    except Exception as e:
        logger.exception("ZERODHA CONNECTION ERROR: %s", e)
        return None, None


def _parse_candle_date(value):
    """Convert Zerodha candle date to a date object."""
    if isinstance(value, datetime):
        return value.date()

    if isinstance(value, date):
        return value

    if isinstance(value, str):
        try:
            return datetime.fromisoformat(
                value.replace("Z", "+00:00")
            ).date()
        except ValueError:
            return None

    return None


def _validate_candle(candle):
    """
    Return (is_valid, reason).

    Zero volume is allowed.
    Zero or negative OHLC prices are rejected.
    Original candle values are never modified.
    """

    required = ("open", "high", "low", "close", "volume")

    for field in required:
        if field not in candle:
            return False, f"MISSING_{field.upper()}"

    try:
        open_price = float(candle["open"])
        high_price = float(candle["high"])
        low_price = float(candle["low"])
        close_price = float(candle["close"])
        volume = float(candle["volume"])
    except (TypeError, ValueError):
        return False, "NON_NUMERIC_VALUE"

    values = (
        open_price,
        high_price,
        low_price,
        close_price,
        volume,
    )

    if not all(math.isfinite(value) for value in values):
        return False, "NON_FINITE_VALUE"

    if min(open_price, high_price, low_price, close_price) <= 0:
        return False, "ZERO_OR_NEGATIVE_OHLC"

    if volume < 0:
        return False, "NEGATIVE_VOLUME"

    if high_price < max(open_price, close_price, low_price):
        return False, "INVALID_HIGH"

    if low_price > min(open_price, close_price, high_price):
        return False, "INVALID_LOW"

    return True, None


def get_historical_data(
    kite,
    instrument_token,
    interval="day",
    days=180,
    symbol=None
):
    """
    Download raw Zerodha candles, validate them and return
    valid candles with data-boundary metadata.

    Existing callers remain compatible because symbol is optional.

    Returned candle dictionaries may contain:
        _data_gap_before: True/False
        _data_gap_days: calendar days since previous valid candle

    These metadata fields allow downstream calculations to avoid
    percentage returns across invalid or unusually long gaps.
    """

    end_date = date.today()
    start_date = end_date - timedelta(days=days)

    # Keep the downloaded source separate and unchanged.
    raw_candles = kite.historical_data(
        instrument_token,
        start_date,
        end_date,
        interval
    )

    if not raw_candles:
        return []

    valid_candles = []
    previous_valid_date = None
    invalid_boundary_pending = False

    for raw_candle in raw_candles:

        # Copy the dictionary. Never edit the downloaded source row.
        candle = dict(raw_candle)

        candle_date = _parse_candle_date(
            candle.get("date")
        )

        is_valid, reason = _validate_candle(candle)

        if candle_date is None:
            is_valid = False
            reason = "INVALID_OR_MISSING_DATE"

        if not is_valid:
            # Each excluded candle gets its own log entry.
            logger.warning(
                "EXCLUDED HISTORICAL CANDLE | "
                "symbol=%s | token=%s | interval=%s | "
                "date=%s | reason=%s | raw_candle=%s",
                symbol or "UNKNOWN",
                instrument_token,
                interval,
                candle.get("date"),
                reason,
                raw_candle
            )

            invalid_boundary_pending = True
            continue

        gap_days = None
        gap_before = invalid_boundary_pending

        if previous_valid_date is not None:
            gap_days = (
                candle_date - previous_valid_date
            ).days

            if gap_days > MAX_GAP_DAYS:
                gap_before = True

                logger.warning(
                    "HISTORICAL DATA GAP | "
                    "symbol=%s | token=%s | interval=%s | "
                    "date=%s | gap_days=%s",
                    symbol or "UNKNOWN",
                    instrument_token,
                    interval,
                    candle.get("date"),
                    gap_days
                )

        # Add metadata to the copied candle only.
        candle["_data_gap_before"] = bool(gap_before)
        candle["_data_gap_days"] = gap_days

        valid_candles.append(candle)

        previous_valid_date = candle_date
        invalid_boundary_pending = False

    excluded_count = len(raw_candles) - len(valid_candles)

    if excluded_count:
        logger.warning(
            "HISTORICAL DATA VALIDATION SUMMARY | "
            "symbol=%s | token=%s | downloaded=%s | "
            "accepted=%s | excluded=%s",
            symbol or "UNKNOWN",
            instrument_token,
            len(raw_candles),
            len(valid_candles),
            excluded_count
        )

    return valid_candles


def get_live_prices(kite, symbols):
    """
    Fetch live NSE prices separately.

    These prices are for dashboard display only,
    not technical indicators or historical trading signals.
    """

    live_prices = {}

    instruments = [
        f"NSE:{str(symbol).upper()}"
        for symbol in symbols
        if symbol
    ]

    for start in range(0, len(instruments), 200):
        batch = instruments[start:start + 200]

        try:
            quotes = kite.ltp(*batch)

            for instrument, quote in quotes.items():
                symbol = instrument.split(":", 1)[-1]

                live_prices[symbol] = round(
                    float(quote["last_price"]), 2
                )

        except Exception as e:
            logger.exception(
                "LIVE PRICE FETCH ERROR: %s", e
            )

    return live_prices
