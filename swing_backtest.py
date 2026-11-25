4import pandas as pd
import numpy as np


def prepare_backtest_data(data):
    """
    Prepare historical daily stock data
    for Swing Trade backtesting.
    """

    if data is None or len(data) == 0:
        return None

    df = pd.DataFrame(data).copy()

    required_columns = [
        "date", "open", "high", "low", "close", "volume"
    ]

    if not all(col in df.columns for col in required_columns):
        return None

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    # Daily moving averages
    df["EMA20"] = df["close"].ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = df["close"].ewm(
        span=50, adjust=False
    ).mean()

    # Average volume
    df["Volume_Avg20"] = df["volume"].rolling(20).mean()

    # True Range and ATR
    previous_close = df["close"].shift(1)

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - previous_close).abs()
    tr3 = (df["low"] - previous_close).abs()

    df["TR"] = pd.concat(
        [tr1, tr2, tr3], axis=1
    ).max(axis=1)

    df["ATR14"] = df["TR"].rolling(14).mean()

    # Previous 20-day resistance, excluding current day
    df["Resistance20"] = (
        df["high"].shift(1).rolling(20).max()
    )

    return df
    
def detect_breakout_signals(df):

    if df is None or df.empty:
        return None

    df = df.copy()

    # Previous 20-day average volume
    df["Previous_Volume_Avg20"] = (
        df["volume"].shift(1).rolling(20).mean()
    )

    # Breakout above previous 20-day resistance
    df["Breakout"] = (
        df["close"] > df["Resistance20"]
    )

    # Volume confirmation
    df["Volume_Confirmed"] = (
        df["volume"] >=
        1.5 * df["Previous_Volume_Avg20"]
    )

    # Avoid excessively extended entries
    df["Not_Extended"] = (
        (df["close"] - df["EMA20"]) <=
        (2 * df["ATR14"])
    )

    # Final breakout candidate
    df["Breakout_Signal"] = (
        df["Breakout"]
        & df["Volume_Confirmed"]
        & df["Not_Extended"]
    )

    return df
    
def simulate_breakout_trade(
    df,
    signal_index,
    target_r=1.5,
    max_holding=10
):

    if signal_index + 1 >= len(df):
        return None

    signal = df.iloc[signal_index]
    next_day = df.iloc[signal_index + 1]

    resistance = signal["Resistance20"]
    atr = signal["ATR14"]

    if pd.isna(resistance) or pd.isna(atr):
        return None

    entry = float(next_day["open"])

    if entry < resistance:
        return None

    if entry > resistance + atr:
        return None

    stop = float(signal["low"] - 0.25 * atr)
    risk = entry - stop

    if risk <= 0:
        return None

    target = entry + (risk * target_r)

    last_index = min(
        signal_index + max_holding,
        len(df) - 1
    )

    exit_price = None
    exit_date = None
    exit_reason = None
    exit_index = None

    for i in range(signal_index + 1, last_index + 1):

        candle = df.iloc[i]

        if candle["open"] <= stop:
            exit_price = float(candle["open"])
            exit_reason = "STOP GAP"
            exit_date = candle["date"]
            exit_index = i
            break

        if candle["open"] >= target:
            exit_price = target
            exit_reason = "TARGET"
            exit_date = candle["date"]
            exit_index = i
            break

        stop_hit = candle["low"] <= stop
        target_hit = candle["high"] >= target

        if stop_hit:
            exit_price = stop
            exit_reason = "STOP LOSS"
            exit_date = candle["date"]
            exit_index = i
            break

        if target_hit:
            exit_price = target
            exit_reason = "TARGET"
            exit_date = candle["date"]
            exit_index = i
            break

    if exit_price is None:
        candle = df.iloc[last_index]
        exit_price = float(candle["close"])
        exit_date = candle["date"]
        exit_reason = "TIME EXIT"
        exit_index = last_index

    pnl_per_share = exit_price - entry

    return {
        "Entry Date": next_day["date"],
        "Entry Price": entry,
        "Stop Loss": stop,
        "Target": target,
        "Exit Date": exit_date,
        "Exit Price": exit_price,
        "Exit Reason": exit_reason,
        "Risk Per Share": risk,
        "P&L Per Share": pnl_per_share,
        "Return R": pnl_per_share / risk,
        "Holding Days": exit_index - signal_index
    }
    def run_breakout_backtest(
    data,
    target_r=1.5,
    max_risk=500
):

    df = prepare_backtest_data(data)

    if df is None:
        return pd.DataFrame()

    df = detect_breakout_signals(df)

    trades = []
    next_available_index = 0

    for i in range(len(df)):

        if i < next_available_index:
            continue

        if not df.iloc[i]["Breakout_Signal"]:
            continue

        trade = simulate_breakout_trade(
            df,
            i,
            target_r=target_r
        )

        if trade is None:
            continue

        risk_per_share = trade["Risk Per Share"]

        quantity = int(max_risk / risk_per_share)

        if quantity < 1:
            continue

        trade["Quantity"] = quantity
        trade["Capital Required"] = (
            quantity * trade["Entry Price"]
        )
        trade["Planned Risk"] = (
            quantity * risk_per_share
        )
        trade["Total P&L"] = (
            quantity * trade["P&L Per Share"]
        )

        trades.append(trade)

        # Prevent overlapping trades in this stock
        next_available_index = i + trade["Holding Days"] + 1
        
def breakout_performance_report(trades):

    if trades is None or trades.empty:
        return {
            "Total Trades": 0,
            "Message": "No trades found"
        }

    pnl = trades["Total P&L"]

    winners = trades[pnl > 0]
    losers = trades[pnl < 0]

    gross_profit = winners["Total P&L"].sum()
    gross_loss = abs(losers["Total P&L"].sum())

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    else:
        profit_factor = (
            float("inf") if gross_profit > 0 else 0
        )

    equity = pd.concat([
        pd.Series([0]),
        pnl.reset_index(drop=True)
    ], ignore_index=True)

    running_peak = equity.cummax()
    drawdown = equity - running_peak

    return {
        "Total Trades": len(trades),
        "Winning Trades": len(winners),
        "Losing Trades": len(losers),
        "Win Rate %": round(
            len(winners) / len(trades) * 100, 2
        ),
        "Total P&L": round(pnl.sum(), 2),
        "Average P&L": round(pnl.mean(), 2),
        "Profit Factor": round(profit_factor, 2),
        "Average Return R": round(
            trades["Return R"].mean(), 2
        ),
        "Maximum Drawdown": round(drawdown.min(), 2)
    }
    
