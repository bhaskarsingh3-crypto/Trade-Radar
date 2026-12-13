"""Single-download orchestration for the three existing scanners.

Strategy functions are imported from scanner_engines.py; this module only
coordinates universes, historical data reuse, progress and result packaging.
"""
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from zerodha_data import get_historical_data, get_live_prices
from instruments import get_instrument_token
from universe import get_nifty200_stocks
from flat_base_ranking import build_ranked_watchlists
from scanner_engines import (
    scan_trade_radar_stock,
    scan_flat_base_stock,
    completed_daily_data,
    calculate_stock_metrics,
    build_momentum_ranking,
)

IST = ZoneInfo("Asia/Kolkata")
HISTORY_DAYS = 1900
REQUEST_DELAY_SECONDS = 0.40


def run_all_scanners(kite, progress_callback=None, status_callback=None):
    """Run Trade Radar, Flat Base and Momentum using one 1900-day fetch per Nifty 200 stock."""
    symbols = get_nifty200_stocks()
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
        # Trade Radar and Flat Base can still complete; Momentum must not
        # silently substitute an incomplete F&O universe.
        fno_error = str(exc)

    trade_rows, trade_errors = [], []
    flat_no_setup_count = 0
    flat_frames, flat_errors = [], []
    momentum_rows, momentum_errors = [], []
    if fno_error:
        momentum_errors.append({"Symbol": "UNIVERSE", "Error": f"F&O eligibility unavailable: {fno_error}"})
    total = len(symbols)

    trade_start = date.today() - timedelta(days=400)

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

            # Preserve Trade Radar's original 400-calendar-day data window.
            trade_candles = [
                row for row in candles
                if pd.Timestamp(row["date"]).date() >= trade_start
            ]

            try:
                trade_rows.append(scan_trade_radar_stock(kite, symbol, trade_candles, token=token))
            except Exception as exc:
                trade_errors.append({"Symbol": symbol, "Error": str(exc)})
                trade_rows.append({"Rank Score": 0, "Stock": symbol, "Signal": "ERROR", "Entry Readiness": "ERROR", "Rank Explanation": str(exc)})

            try:
                flat_setups, _reason = scan_flat_base_stock(kite, symbol, candles, token=token)
                if flat_setups is not None and not flat_setups.empty:
                    flat_frames.append(flat_setups)
                elif _reason == "No qualifying base":
                    flat_no_setup_count += 1
                else:
                    flat_errors.append({"Symbol": symbol, "Error": _reason or "No usable Flat Base result"})
            except Exception as exc:
                flat_errors.append({"Symbol": symbol, "Error": str(exc)})

            if symbol in fno_symbols and not fno_error:
                try:
                    momentum_daily = completed_daily_data(candles)
                    if momentum_daily.empty:
                        momentum_errors.append({"Symbol": symbol, "Error": "No usable daily history"})
                    else:
                        metric, reason = calculate_stock_metrics(symbol, momentum_daily)
                        if metric is not None:
                            momentum_rows.append(metric)
                        else:
                            momentum_errors.append({"Symbol": symbol, "Error": reason})
                except Exception as exc:
                    momentum_errors.append({"Symbol": symbol, "Error": str(exc)})

        except Exception as exc:
            message = str(exc)
            trade_errors.append({"Symbol": symbol, "Error": message})
            trade_rows.append({"Rank Score": 0, "Stock": symbol, "Signal": "ERROR", "Entry Readiness": "ERROR", "Rank Explanation": message})
            flat_errors.append({"Symbol": symbol, "Error": message})
            if symbol in fno_symbols and not fno_error:
                momentum_errors.append({"Symbol": symbol, "Error": message})

        if progress_callback:
            progress_callback(index / total)
        if index < total:
            time.sleep(REQUEST_DELAY_SECONDS)

    # Live CMP is display-only, matching the original Trade Radar page.
    live_prices = get_live_prices(kite, symbols)
    for row in trade_rows:
        symbol = row.get("Stock")
        row["Live CMP"] = live_prices.get(symbol) if symbol else None

    trade_df = pd.DataFrame(trade_rows)
    if not trade_df.empty and "Rank Score" in trade_df.columns:
        trade_df = trade_df.sort_values("Rank Score", ascending=False).reset_index(drop=True)

    flat_df = pd.concat(flat_frames, ignore_index=True) if flat_frames else pd.DataFrame()
    if not flat_df.empty:
        flat_scored, flat_swing, flat_positional = build_ranked_watchlists(flat_df)
    else:
        flat_scored = flat_swing = flat_positional = pd.DataFrame()

    momentum_df = build_momentum_ranking(momentum_rows)
    scan_time = datetime.now(IST).strftime("%d-%b-%Y %I:%M %p")
    return {
        "scan_time": scan_time,
        "stocks_count": total,
        "fno_count": len(fno_symbols.intersection(set(symbols))),
        "trade_radar_results": trade_df,
        "trade_radar_errors": pd.DataFrame(trade_errors),
        "flat_base_results": flat_df,
        "flat_base_scored": flat_scored,
        "flat_base_swing": flat_swing,
        "flat_base_positional": flat_positional,
        "flat_base_errors": pd.DataFrame(flat_errors),
        "flat_base_scan_summary": {
            "scanned": total,
            "observations": len(flat_df),
            "no_setup": flat_no_setup_count,
            "errors": len(flat_errors),
            "scan_time": scan_time,
        },
        "momentum_results": momentum_df,
        "momentum_errors": pd.DataFrame(momentum_errors),
        "momentum_scan_time": scan_time,
        "trade_radar_scan_time": scan_time,
        "trade_radar_stocks_count": total,
    }
