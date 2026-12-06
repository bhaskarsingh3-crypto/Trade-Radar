"""
PRICE ACTION BACKTEST - INDEPENDENT RESEARCH MODULE
===================================================
Tests five bullish entry setups on the fixed 50-stock research basket.

This file does NOT modify app.py, strategy.py, or the Flat Base engine.

Data source/API follows the existing research runner:
    kite, profile = connect_zerodha()
    token = get_instrument_token(kite, symbol)
    candles = get_historical_data(kite, token, interval="day", days=HISTORY_DAYS)

Entry: next trading session open after a completed daily signal.
Exits: stop-loss or 3/5/10 trading-session horizon.
Costs: 0.25% round trip.

IMPORTANT:
- Research only. No orders are placed.
- Results depend on historical data quality and the rule definitions below.
- Weekly trend is mapped only from completed W-FRI candles.
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token


# =========================================================
# SETTINGS
# =========================================================

PILOT_STOCKS = [
    "HDFCBANK", "SBIN", "RELIANCE", "INFY", "LT",
    "BHARTIARTL", "SUNPHARMA", "MARUTI", "ITC", "HINDALCO",
    "ULTRACEMCO", "POWERGRID", "DLF", "TITAN", "ADANIPORTS",
    "ICICIBANK", "AXISBANK", "KOTAKBANK", "INDUSINDBK",
    "BANKBARODA", "CANBK", "PNB", "BAJFINANCE", "BAJAJFINSV",
    "TCS", "HCLTECH", "WIPRO", "TECHM", "LTIM", "ONGC",
    "COALINDIA", "NTPC", "BPCL", "IOC", "GAIL", "TATAPOWER",
    "M&M", "EICHERMOT", "BAJAJ-AUTO", "TVSMOTOR", "HINDUNILVR",
    "ASIANPAINT", "NESTLEIND", "TRENT", "CIPLA", "DRREDDY",
    "DIVISLAB", "APOLLOHOSP", "SIEMENS", "BEL"
]

HISTORY_DAYS = 1825
HOLDING_PERIODS = (3, 5, 10)
ROUND_TRIP_COST_PCT = 0.25
OUTPUT_DIR = Path("price_action_backtest_results")
REQUEST_DELAY_SECONDS = 0.35

SETUP_NAMES = [
    "EMA20 PULLBACK - BULLISH ENGULFING",
    "EMA20 PULLBACK - HAMMER / REJECTION",
    "EMA20 PULLBACK - STRONG BULLISH CLOSE",
    "EMA20 PULLBACK - INSIDE BAR BREAKOUT",
    "BREAKOUT RETEST - BULLISH CONFIRMATION",
]


# =========================================================
# DATA PREPARATION
# =========================================================

def normalize_ohlc(raw):
    """Convert Kite historical candles into a clean OHLCV dataframe."""
    df = pd.DataFrame(raw).copy()
    if df.empty:
        return df

    required = ["date", "open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing candle columns: {missing}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    # Kite dates may be timezone-aware. Normalize to local-naive dates.
    if getattr(df["date"].dt, "tz", None) is not None:
        df["date"] = df["date"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

    df = df.dropna(subset=required).sort_values("date")
    df = df.drop_duplicates("date", keep="last").set_index("date")

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" not in df.columns:
        df["volume"] = 0
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0)

    df = df.dropna(subset=["open", "high", "low", "close"])
    return df


def add_daily_indicators(df):
    df = df.copy()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()

    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    df["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    candle_range = (df["high"] - df["low"]).replace(0, np.nan)
    df["body"] = (df["close"] - df["open"]).abs()
    df["body_pct_range"] = df["body"] / candle_range
    df["close_location"] = (df["close"] - df["low"]) / candle_range
    df["upper_wick"] = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_wick"] = df[["open", "close"]].min(axis=1) - df["low"]

    # Completed weekly candles only. W-FRI labels a weekly candle by Friday.
    # A daily candle can use a weekly row only once its label date has arrived.
    weekly = df.resample("W-FRI").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last"
    }).dropna()

    weekly["ema20w"] = weekly["close"].ewm(span=20, adjust=False).mean()
    weekly["ema50w"] = weekly["close"].ewm(span=50, adjust=False).mean()
    weekly["weekly_bull"] = (
        (weekly["close"] > weekly["ema20w"]) &
        (weekly["ema20w"] > weekly["ema50w"])
    )

    daily_dates = pd.DataFrame({"date": df.index})
    weekly_map = weekly[["weekly_bull"]].reset_index()
    weekly_map.columns = ["date", "weekly_bull"]
    mapped = pd.merge_asof(
        daily_dates.sort_values("date"),
        weekly_map.sort_values("date"),
        on="date",
        direction="backward"
    ).set_index("date")

    df["weekly_bull"] = mapped["weekly_bull"].reindex(df.index).fillna(False)
    df["daily_bull"] = (df["close"] > df["ema50"]) & (df["ema20"] > df["ema50"])

    # EMA20 pullback: intraday low comes within 1% of EMA20 and close
    # finishes no more than 1% below EMA20.
    df["ema20_pullback"] = (
        (df["low"] <= df["ema20"] * 1.01) &
        (df["low"] >= df["ema20"] * 0.97) &
        (df["close"] >= df["ema20"] * 0.99)
    )

    # Prior 20-session closing breakout level; exclude current candle.
    df["prior_20_high"] = df["high"].rolling(20).max().shift(1)
    df["breakout_level"] = df["prior_20_high"]

    # Recent breakout in the preceding 2-10 sessions.
    df["recent_breakout_level"] = np.nan
    for i in range(len(df)):
        start = max(0, i - 10)
        end = max(0, i - 1)
        if end > start:
            prior = df.iloc[start:end]
            broke = prior[prior["close"] > prior["prior_20_high"]]
            if not broke.empty:
                df.iloc[i, df.columns.get_loc("recent_breakout_level")] = (
                    broke.iloc[-1]["prior_20_high"]
                )

    return df


# =========================================================
# PRICE-ACTION SETUPS
# =========================================================

def build_signals(df):
    d = df.copy()
    prev_open = d["open"].shift(1)
    prev_close = d["close"].shift(1)
    prev_high = d["high"].shift(1)

    bullish_engulfing = (
        (d["close"] > d["open"]) &
        (prev_close < prev_open) &
        (d["open"] <= prev_close) &
        (d["close"] >= prev_open) &
        (d["body"] >= (prev_open - prev_close).abs())
    )

    hammer = (
        (d["close"] > d["open"]) &
        (d["lower_wick"] >= d["body"] * 2.0) &
        (d["upper_wick"] <= d["body"] * 0.75) &
        (d["close_location"] >= 0.60)
    )

    strong_close = (
        (d["close"] > d["open"]) &
        (d["body_pct_range"] >= 0.60) &
        (d["close_location"] >= 0.80)
    )

    # Inside bar is confirmed by a close above the previous inside-bar high.
    inside_bar_breakout = (
        (d["high"].shift(1) < d["high"].shift(2)) &
        (d["low"].shift(1) > d["low"].shift(2)) &
        (d["close"] > prev_high) &
        (d["close"] > d["open"])
    )

    # Breakout retest: prior 20-day closing breakout occurred 2-10 sessions
    # earlier; current low retests level within 1%, then closes back above it.
    level = d["recent_breakout_level"]
    breakout_retest = (
        level.notna() &
        (d["low"] <= level * 1.01) &
        (d["low"] >= level * 0.99) &
        (d["close"] > level) &
        (d["close"] > d["open"])
    )

    common = d["weekly_bull"] & d["daily_bull"]
    pullback = common & d["ema20_pullback"]

    d[SETUP_NAMES[0]] = pullback & bullish_engulfing
    d[SETUP_NAMES[1]] = pullback & hammer
    d[SETUP_NAMES[2]] = pullback & strong_close
    d[SETUP_NAMES[3]] = pullback & inside_bar_breakout
    d[SETUP_NAMES[4]] = common & breakout_retest

    return d


# =========================================================
# BACKTEST
# =========================================================

def backtest_stock(symbol, df):
    rows = []
    if df.empty or len(df) < 100:
        return rows

    # A signal on the final row cannot be entered next session.
    for setup in SETUP_NAMES:
        signal_positions = np.flatnonzero(df[setup].fillna(False).to_numpy())

        for pos in signal_positions:
            entry_pos = pos + 1
            if entry_pos >= len(df):
                continue

            signal = df.iloc[pos]
            entry_bar = df.iloc[entry_pos]
            entry = float(entry_bar["open"])
            atr = float(signal["atr14"])
            signal_low = float(signal["low"])

            if not np.isfinite(entry) or entry <= 0:
                continue
            if not np.isfinite(atr) or atr <= 0:
                continue

            stop = signal_low - (0.5 * atr)
            if stop <= 0 or stop >= entry:
                continue

            for horizon in HOLDING_PERIODS:
                last_pos = min(entry_pos + horizon - 1, len(df) - 1)
                exit_price = float(df.iloc[last_pos]["close"])
                exit_date = df.index[last_pos]
                exit_reason = "TIME EXIT"
                stopped = False
                actual_sessions = last_pos - entry_pos + 1

                # Conservative daily-bar stop handling. If the entry-day low
                # crosses the stop, assume stop fill at stop (not at open).
                for j in range(entry_pos, last_pos + 1):
                    bar = df.iloc[j]
                    if float(bar["low"]) <= stop:
                        # If the session opens below the stop, use the open
                        # as the fill to account for an adverse gap.
                        exit_price = min(stop, float(bar["open"]))
                        exit_date = df.index[j]
                        exit_reason = "STOP LOSS"
                        stopped = True
                        actual_sessions = j - entry_pos + 1
                        break

                gross_return = ((exit_price / entry) - 1.0) * 100.0
                net_return = gross_return - ROUND_TRIP_COST_PCT

                rows.append({
                    "Symbol": symbol,
                    "Setup": setup,
                    "Holding Sessions": horizon,
                    "Signal Date": df.index[pos].date().isoformat(),
                    "Entry Date": df.index[entry_pos].date().isoformat(),
                    "Exit Date": exit_date.date().isoformat(),
                    "Signal Close": round(float(signal["close"]), 2),
                    "Entry Price": round(entry, 2),
                    "Stop Loss": round(stop, 2),
                    "Exit Price": round(exit_price, 2),
                    "Exit Reason": exit_reason,
                    "Stopped Out": stopped,
                    "Actual Holding Sessions": actual_sessions,
                    "Gross Return %": round(gross_return, 4),
                    "Trading Cost %": ROUND_TRIP_COST_PCT,
                    "Net Return %": round(net_return, 4),
                    "Win": net_return > 0
                })

    return rows


def performance_report(trades):
    columns = [
        "Setup", "Holding Sessions", "Trades", "Win Rate %",
        "Average Net Return %", "Average Win %", "Average Loss %",
        "Profit Factor", "Stopped Out"
    ]
    if trades.empty:
        return pd.DataFrame(columns=columns)

    output = []
    for (setup, horizon), group in trades.groupby(["Setup", "Holding Sessions"]):
        wins = group.loc[group["Net Return %"] > 0, "Net Return %"]
        losses = group.loc[group["Net Return %"] < 0, "Net Return %"]
        gross_profit = wins.sum()
        gross_loss = abs(losses.sum())
        pf = gross_profit / gross_loss if gross_loss > 0 else np.nan

        output.append({
            "Setup": setup,
            "Holding Sessions": horizon,
            "Trades": len(group),
            "Win Rate %": round(group["Win"].mean() * 100, 2),
            "Average Net Return %": round(group["Net Return %"].mean(), 3),
            "Average Win %": round(wins.mean(), 3) if len(wins) else 0,
            "Average Loss %": round(losses.mean(), 3) if len(losses) else 0,
            "Profit Factor": round(pf, 3) if np.isfinite(pf) else np.nan,
            "Stopped Out": int(group["Stopped Out"].sum())
        })

    return pd.DataFrame(output, columns=columns).sort_values(
        ["Setup", "Holding Sessions"]
    )


# =========================================================
# MAIN RUNNER
# =========================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("PRICE ACTION BACKTEST - 50 STOCK PILOT")
    print("Independent research | No automatic order placement")
    print("=" * 65)

    kite, profile = connect_zerodha()
    print("Zerodha connected.")

    all_trades = []
    failed = []
    no_signals = []

    for number, symbol in enumerate(PILOT_STOCKS, start=1):
        print(f"[{number}/{len(PILOT_STOCKS)}] Processing {symbol}...")

        try:
            token = get_instrument_token(kite, symbol)
            if not token:
                failed.append({"Symbol": symbol, "Reason": "Instrument token not found"})
                continue

            candles = get_historical_data(
                kite,
                token,
                interval="day",
                days=HISTORY_DAYS
            )
            df = normalize_ohlc(candles)

            if df.empty:
                failed.append({"Symbol": symbol, "Reason": "No historical candles"})
                continue

            # Exclude today's incomplete candle before 3:45 PM IST.
            now = pd.Timestamp.now(tz="Asia/Kolkata")
            today = now.date()
            if now.hour < 15 or (now.hour == 15 and now.minute < 45):
                df = df[df.index.date < today]

            if len(df) < 100:
                failed.append({"Symbol": symbol, "Reason": "Insufficient history"})
                continue

            df = add_daily_indicators(df)
            df = build_signals(df)

            stock_trades = backtest_stock(symbol, df)
            if stock_trades:
                all_trades.extend(stock_trades)
            else:
                no_signals.append({"Symbol": symbol, "Reason": "No qualifying signals"})

        except Exception as exc:
            failed.append({"Symbol": symbol, "Reason": str(exc)[:250]})

        time.sleep(REQUEST_DELAY_SECONDS)

    trades_df = pd.DataFrame(all_trades)
    summary_df = performance_report(trades_df)

    trades_path = OUTPUT_DIR / "price_action_trades.csv"
    summary_path = OUTPUT_DIR / "price_action_summary.csv"
    failed_path = OUTPUT_DIR / "failed_stocks.csv"
    no_signal_path = OUTPUT_DIR / "stocks_without_signals.csv"

    trades_df.to_csv(trades_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    pd.DataFrame(failed).to_csv(failed_path, index=False)
    pd.DataFrame(no_signals).to_csv(no_signal_path, index=False)

    print("\n" + "=" * 65)
    print("BACKTEST COMPLETE")
    print("=" * 65)
    print(f"Stocks in basket: {len(PILOT_STOCKS)}")
    print(f"Stocks with errors: {len(failed)}")
    print(f"Stocks without signals: {len(no_signals)}")
    print(f"Total trade records: {len(trades_df)}")

    if not summary_df.empty:
        print("\nPERFORMANCE SUMMARY")
        print(summary_df.to_string(index=False))
    else:
        print("\nNo qualifying trades were generated.")

    print(f"\nResults saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
