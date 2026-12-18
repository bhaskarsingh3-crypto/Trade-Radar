"""Independent V3 research: engulfing-volume exits with concurrent portfolio accounting.

Research only. No order placement and no live scanner imports beyond the shared
Zerodha data/instrument helpers and V2's signal preparation.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from price_action_backtest_v2 import STOCKS, HISTORY_DAYS, DELAY, prepare, SETUPS
from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token

OUT = Path("price_action_v3_results")
COST_PCT = 0.25  # round-trip percentage cost, deducted once per completed trade
MAX_SLOTS = 10
SETUP = "ENGULFING + VOLUME"
EXIT_MODES = ("FIXED_5", "FIXED_10", "EMA20_TWO_CLOSES")


def portfolio_equity(cash, positions, frames, date):
    """Cash plus marked-to-market market value of every open position."""
    equity = float(cash)
    for symbol, pos in positions.items():
        frame = frames[symbol]
        # Carry forward the last available close on dates when this symbol has
        # no candle; never drop an open holding from portfolio equity.
        available = frame.index.searchsorted(date, side="right") - 1
        if available >= 0:
            equity += pos["shares"] * float(frame.iloc[available].close)
    return equity


def simulate_portfolio(frames, mode):
    """Long-only, cash-funded portfolio with at most 10 equal-sized positions.

    Signals are generated at a completed close and entered at the next session
    open. Each new position targets 1/MAX_SLOTS of current portfolio equity.
    Open positions are marked to market daily. Stop gaps execute at the open
    when the open is below the stop; otherwise at the stop price.
    """
    dates = sorted(set().union(*(set(frame.index) for frame in frames.values())))
    cash = 100.0
    positions = {}
    trades = []
    daily = []
    pending = {}

    for date in dates:
        # Process stop/time/momentum exits before new entries for this session.
        for symbol, pos in list(positions.items()):
            frame = frames[symbol]
            if date not in frame.index or date <= pos["entry_date"]:
                continue
            bar = frame.loc[date]
            exit_price = None
            reason = None

            if float(bar.low) <= pos["stop"]:
                exit_price = min(pos["stop"], float(bar.open))
                reason = "STOP LOSS"
            else:
                pos["below_count"] = (
                    pos["below_count"] + 1
                    if float(bar.close) < float(bar.ema20) else 0
                )
                age = frame.index.get_loc(date) - frame.index.get_loc(pos["entry_date"])
                if mode == "EMA20_TWO_CLOSES" and pos["below_count"] >= 2:
                    exit_price, reason = float(bar.close), "TWO CLOSES BELOW EMA20"
                elif mode == "FIXED_5" and age >= 5:
                    exit_price, reason = float(bar.close), "5 SESSION EXIT"
                elif mode == "FIXED_10" and age >= 10:
                    exit_price, reason = float(bar.close), "10 SESSION EXIT"

            if exit_price is not None:
                gross_proceeds = pos["shares"] * exit_price
                net_proceeds = gross_proceeds * (1 - COST_PCT / 100)
                cash += net_proceeds
                net_return = (net_proceeds / pos["capital"] - 1) * 100
                trades.append({
                    "Symbol": symbol,
                    "Mode": mode,
                    "Signal Date": pos["signal_date"],
                    "Entry Date": pos["entry_date"].date().isoformat(),
                    "Exit Date": date.date().isoformat(),
                    "Entry": round(pos["entry"], 2),
                    "Exit": round(exit_price, 2),
                    "Stop": round(pos["stop"], 2),
                    "Exit Reason": reason,
                    "Net Return %": round(net_return, 4),
                    "Capital Deployed": round(pos["capital"], 4),
                })
                del positions[symbol]

        # Enter signals formed on the previous completed session at today's open.
        candidates = pending.pop(date, [])
        for symbol, signal_date, stop in sorted(candidates):
            if symbol in positions or len(positions) >= MAX_SLOTS:
                continue
            bar = frames[symbol].loc[date]
            entry = float(bar.open)
            if not np.isfinite(entry) or entry <= 0 or stop <= 0 or stop >= entry:
                continue

            current_equity = portfolio_equity(cash, positions, frames, date)
            allocation = current_equity / MAX_SLOTS
            if allocation <= 0 or cash + 1e-9 < allocation:
                continue

            shares = allocation / entry
            cash -= allocation
            positions[symbol] = {
                "entry": entry,
                "stop": float(stop),
                "capital": allocation,
                "shares": shares,
                "entry_date": date,
                "signal_date": signal_date,
                "below_count": 0,
            }

        equity = portfolio_equity(cash, positions, frames, date)
        daily.append({
            "Date": date.date().isoformat(),
            "Mode": mode,
            "Equity": equity,
            "Cash": cash,
            "Open Positions": len(positions),
        })

        # Queue signals for the next available trading session of each symbol.
        for symbol, frame in frames.items():
            if date not in frame.index or not bool(frame.loc[date, SETUP]):
                continue
            index = frame.index.get_loc(date)
            if index + 1 >= len(frame.index):
                continue
            next_date = frame.index[index + 1]
            stop = float(frame.loc[date, "low"]) - 0.5 * float(frame.loc[date, "atr14"])
            pending.setdefault(next_date, []).append(
                (symbol, date.date().isoformat(), stop)
            )

    # Record any still-open positions at the final available close as unrealized
    # end-of-data exits. The final daily equity already marks them to market.
    for symbol, pos in list(positions.items()):
        frame = frames[symbol]
        last_date = frame.index[-1]
        last_close = float(frame.loc[last_date, "close"])
        net_proceeds = pos["shares"] * last_close * (1 - COST_PCT / 100)
        net_return = (net_proceeds / pos["capital"] - 1) * 100
        trades.append({
            "Symbol": symbol,
            "Mode": mode,
            "Signal Date": pos["signal_date"],
            "Entry Date": pos["entry_date"].date().isoformat(),
            "Exit Date": last_date.date().isoformat(),
            "Entry": round(pos["entry"], 2),
            "Exit": round(last_close, 2),
            "Stop": round(pos["stop"], 2),
            "Exit Reason": "END OF DATA (MARKED)",
            "Net Return %": round(net_return, 4),
            "Capital Deployed": round(pos["capital"], 4),
        })

    return pd.DataFrame(trades), pd.DataFrame(daily)


def summarize_portfolio(trades, daily):
    rows = []
    for mode in EXIT_MODES:
        t = trades[trades["Mode"] == mode] if not trades.empty else pd.DataFrame()
        d = daily[daily["Mode"] == mode].copy() if not daily.empty else pd.DataFrame()
        if d.empty:
            continue
        d["Peak"] = d["Equity"].cummax()
        d["Drawdown %"] = (d["Equity"] / d["Peak"] - 1) * 100
        returns = t["Net Return %"].astype(float) if not t.empty else pd.Series(dtype=float)
        wins = returns[returns > 0]
        losses = returns[returns < 0]
        pf = wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() else np.nan
        rows.append({
            "Mode": mode,
            "Trades": len(t),
            "Win Rate %": round((returns > 0).mean() * 100, 2) if len(t) else 0,
            "Average Net Trade %": round(returns.mean(), 3) if len(t) else 0,
            "Profit Factor (trade returns)": round(pf, 3) if np.isfinite(pf) else np.nan,
            "Portfolio Max Drawdown %": round(d["Drawdown %"].min(), 2),
            "Ending Portfolio Equity": round(float(d["Equity"].iloc[-1]), 3),
            "Max Concurrent Positions": int(d["Open Positions"].max()),
        })
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    kite, _ = connect_zerodha()
    if kite is None:
        raise RuntimeError("Zerodha authentication failed. No historical scan was started.")
    print("Zerodha authentication successful.", flush=True)

    frames = {}
    failed = []
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    for index, symbol in enumerate(STOCKS, 1):
        print(f"[{index}/{len(STOCKS)}] {symbol}", flush=True)
        try:
            token = get_instrument_token(kite, symbol)
            if not token:
                raise RuntimeError("Instrument token not found")
            raw = get_historical_data(kite, token, interval="day", days=HISTORY_DAYS)
            frame = prepare(raw)
            if now.hour < 15 or (now.hour == 15 and now.minute < 45):
                frame = frame[frame.index.date < now.date()]
            if len(frame) < 100:
                raise RuntimeError(f"Insufficient candles: {len(frame)}")
            frames[symbol] = frame
        except Exception as exc:
            failed.append({"Symbol": symbol, "Reason": str(exc)[:250]})
        time.sleep(DELAY)

    if not frames:
        raise RuntimeError("No valid stock histories downloaded; refusing to create empty results.")

    all_trades = []
    all_daily = []
    for mode in EXIT_MODES:
        trades, daily = simulate_portfolio(frames, mode)
        if not trades.empty:
            all_trades.append(trades)
        if not daily.empty:
            all_daily.append(daily)

    trade_df = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    daily_df = pd.concat(all_daily, ignore_index=True) if all_daily else pd.DataFrame()
    summary = summarize_portfolio(trade_df, daily_df)

    trade_df.to_csv(OUT / "trades.csv", index=False)
    daily_df.to_csv(OUT / "daily_equity.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(failed).to_csv(OUT / "failed_stocks.csv", index=False)

    print(summary.to_string(index=False), flush=True)
    print(f"Completed: {len(frames)}/{len(STOCKS)} stocks; {len(trade_df)} completed position records.", flush=True)


if __name__ == "__main__":
    main()
