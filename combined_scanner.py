"""Single-download orchestration for Short-Term, Momentum and Long-Term."""
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from zerodha_data import get_historical_data, get_live_prices
from instruments import get_instrument_token
from universe import get_nifty200_stocks, get_nifty500_stocks, get_long_term_stocks
from long_term_engine import build_long_term_scan
from momentum_engine import (
    completed_daily_data,
    calculate_stock_metrics,
    build_momentum_ranking,
)

IST = ZoneInfo("Asia/Kolkata")
HISTORY_DAYS = 1900
REQUEST_DELAY_SECONDS = 0.40


def run_all_scanners(kite, progress_callback=None, status_callback=None, held_symbols=None, long_term_universe="Nifty 500"):
    """Run Short-Term and Momentum on Nifty 200/F&O; Long-Term on its selected universe."""
    symbols = get_nifty200_stocks()
    long_term_symbols = get_long_term_stocks(long_term_universe)
    additional_long_term_symbols = [s for s in long_term_symbols if s not in set(symbols)]
    held_symbols = list(dict.fromkeys(
        str(value).strip().upper()
        for value in (held_symbols or [])
        if str(value).strip()
    ))
    momentum_daily_history = {}
    long_term_daily_history = {}
    swing_daily_history = {}
    short_term_breadth_history = {}
    short_term_breadth_errors = []
    long_term_scan_errors = []
    fno_symbols = set()
    fno_error = None
    try:
        nfo = pd.DataFrame(kite.instruments("NFO"))
        required = {"name", "instrument_type"}
        if not required.issubset(nfo.columns):
            raise ValueError("Zerodha NFO instrument master is missing required fields")
        fno_symbols = set(
            nfo.loc[
                nfo["instrument_type"].astype(str).str.upper().eq("FUT"),
                "name"
            ].astype(str).str.strip().str.upper()
        )
    except Exception as exc:
        # Short-Term and Long-Term can still complete; Momentum must not
        # silently substitute an incomplete F&O universe.
        fno_error = str(exc)

    momentum_rows, momentum_errors = [], []
    if fno_error:
        momentum_errors.append({"Symbol": "UNIVERSE", "Error": f"F&O eligibility unavailable: {fno_error}"})
    total = len(symbols)

    for index, symbol in enumerate(symbols, start=1):
        if status_callback:
            status_callback(f"Downloading once: {symbol} ({index}/{total})")

        try:
            token = get_instrument_token(kite, symbol)
            if token is None:
                raise ValueError("NSE instrument token not found")

            candles = get_historical_data(
                kite, token, interval="day", days=HISTORY_DAYS, symbol=symbol
            )
            if not candles:
                raise ValueError("No valid historical candles received")

            try:
                long_term_daily_history[symbol] = candles
                swing_daily_history[symbol] = candles
                momentum_daily = completed_daily_data(candles)
                if symbol in held_symbols:
                    momentum_daily_history[symbol] = momentum_daily.copy()
                if symbol in fno_symbols and not fno_error:
                    if momentum_daily.empty:
                        momentum_errors.append({"Symbol": symbol, "Error": "No usable daily history"})
                    else:
                        metric, reason = calculate_stock_metrics(symbol, momentum_daily)
                        if metric is not None:
                            momentum_rows.append(metric)
                        else:
                            momentum_errors.append({"Symbol": symbol, "Error": reason})
            except Exception as exc:
                if symbol in held_symbols or (symbol in fno_symbols and not fno_error):
                    momentum_errors.append({"Symbol": symbol, "Error": str(exc)})

        except Exception as exc:
            message = str(exc)
            long_term_scan_errors.append({"Symbol": symbol, "Error": message})
            if symbol in fno_symbols and not fno_error:
                momentum_errors.append({"Symbol": symbol, "Error": message})

        if progress_callback:
            progress_callback(index / (total + len(additional_long_term_symbols)))
        if index < total:
            time.sleep(REQUEST_DELAY_SECONDS)

    # Fetch constituents unique to the selected Long-Term universe only.
    for offset, symbol in enumerate(additional_long_term_symbols, start=1):
        if status_callback:
            status_callback(f"Downloading Long-Term only: {symbol} ({offset}/{len(additional_long_term_symbols)})")
        try:
            token = get_instrument_token(kite, symbol)
            if token is None:
                raise ValueError("NSE instrument token not found")
            candles = get_historical_data(kite, token, interval="day", days=HISTORY_DAYS, symbol=symbol)
            if not candles:
                raise ValueError("No valid historical candles received")
            long_term_daily_history[symbol] = candles
        except Exception as exc:
            long_term_scan_errors.append({"Symbol": symbol, "Error": str(exc)})
        if progress_callback:
            progress_callback((total + offset) / (total + len(additional_long_term_symbols)))
        if offset < len(additional_long_term_symbols):
            time.sleep(REQUEST_DELAY_SECONDS)

    # The Short-Term strategy's market filter is always calculated on the
    # current Nifty 500 universe, independent of the Long-Term page selection.
    try:
        breadth_symbols = get_nifty500_stocks()
        short_term_breadth_expected = len(breadth_symbols)
        for offset, symbol in enumerate(breadth_symbols, start=1):
            if symbol in long_term_daily_history:
                short_term_breadth_history[symbol] = long_term_daily_history[symbol]
                continue
            if symbol in swing_daily_history:
                short_term_breadth_history[symbol] = swing_daily_history[symbol]
                continue
            if status_callback:
                status_callback(f"Downloading Short-Term breadth data: {symbol} ({offset}/{len(breadth_symbols)})")
            try:
                token = get_instrument_token(kite, symbol)
                if token is None:
                    raise ValueError("NSE instrument token not found")
                candles = get_historical_data(kite, token, interval="day", days=HISTORY_DAYS, symbol=symbol)
                if not candles:
                    raise ValueError("No valid historical candles received")
                short_term_breadth_history[symbol] = candles
                time.sleep(REQUEST_DELAY_SECONDS)
            except Exception as exc:
                short_term_breadth_errors.append({"Symbol": symbol, "Error": str(exc)})
    except Exception as exc:
        short_term_breadth_expected = 500
        short_term_breadth_errors.append({"Symbol": "NIFTY 500 UNIVERSE", "Error": str(exc)})

    # Download history for tracked holdings outside Nifty 200 as well.
    # They are monitored for HOLD / REVIEW / SELL, but never added to the
    # Momentum ranking universe.
    for held_symbol in held_symbols:
        if held_symbol in symbols:
            continue
        try:
            token = get_instrument_token(kite, held_symbol)
            if token is None:
                momentum_errors.append({"Symbol": held_symbol, "Error": "NSE instrument token not found for tracked holding"})
                continue
            candles = get_historical_data(
                kite, token, interval="day", days=HISTORY_DAYS, symbol=held_symbol
            )
            history = completed_daily_data(candles)
            if history.empty:
                momentum_errors.append({"Symbol": held_symbol, "Error": "No usable daily history for tracked holding"})
            else:
                momentum_daily_history[held_symbol] = history.copy()
        except Exception as exc:
            momentum_errors.append({"Symbol": held_symbol, "Error": f"Tracked holding history: {exc}"})

    # Live CMP is display-only. A quote outage must not discard technical scans.
    live_price_error = None
    try:
        live_prices = get_live_prices(kite, symbols)
    except Exception as exc:
        live_prices = {}
        live_price_error = str(exc)
    momentum_df = build_momentum_ranking(momentum_rows)
    long_term_df, long_term_errors, long_term_count = build_long_term_scan(long_term_daily_history, total_count=len(long_term_symbols), benchmark_label=long_term_universe)
    if long_term_scan_errors:
        long_term_errors = pd.concat([long_term_errors, pd.DataFrame(long_term_scan_errors)], ignore_index=True)
    scan_time = datetime.now(IST).strftime("%d-%b-%Y %I:%M %p")
    return {
        "scan_time": scan_time,
        "stocks_count": total,
        "lt_universe": long_term_universe,
        "fno_count": len(fno_symbols.intersection(set(symbols))),
        "momentum_results": momentum_df,
        "swing_daily_history": swing_daily_history,
        "short_term_breadth_history": short_term_breadth_history,
        "short_term_breadth_expected": short_term_breadth_expected,
        "short_term_breadth_errors": short_term_breadth_errors,
        "momentum_daily_history": momentum_daily_history,
        "momentum_errors": pd.DataFrame(momentum_errors),
        "live_prices": live_prices,
        "live_price_error": live_price_error,
        "momentum_scan_time": scan_time,
        "lt_signals": long_term_df,
        "lt_errors": long_term_errors,
        "lt_scan_count": long_term_count,
        "lt_scan_time": scan_time,
        "lt_entry_mode": "Existing EMA21",
    }
