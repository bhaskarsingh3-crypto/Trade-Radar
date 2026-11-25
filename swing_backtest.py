
import pandas as pd
import numpy as np


def prepare_backtest_data(data):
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

    df["EMA20"] = df["close"].ewm(
        span=20, adjust=False
    ).mean()

    df["EMA50"] = df["close"].ewm(
        span=50, adjust=False
    ).mean()

    df["Volume_Avg20"] = df["volume"].rolling(20).mean()

    previous_close = df["close"].shift(1)

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - previous_close).abs()
    tr3 = (df["low"] - previous_close).abs()

    df["TR"] = pd.concat(
        [tr1, tr2, tr3], axis=1
    ).max(axis=1)

    df["ATR14"] = df["TR"].rolling(14).mean()

    df["Resistance20"] = (
        df["high"].shift(1).rolling(20).max()
    )

    return df


def detect_breakout_signals(df):
    if df is None or df.empty:
        return None

    df = df.copy()

    df["Previous_Volume_Avg20"] = (
        df["volume"].shift(1).rolling(20).mean()
    )

    df["Breakout"] = (
        df["close"] > df["Resistance20"]
    )

    df["Volume_Confirmed"] = (
        df["volume"] >=
        1.5 * df["Previous_Volume_Avg20"]
    )

    df["Not_Extended"] = (
    (df["close"] > df["EMA20"])
    &
    ((df["close"] - df["EMA20"]) <=
     (2 * df["ATR14"]))
)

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
    max_holding=10,
    slippage_pct=0.001
):
    if signal_index + 1 >= len(df):
        return None

    signal = df.iloc[signal_index]
    next_day = df.iloc[signal_index + 1]

    resistance = signal["Resistance20"]
    atr = signal["ATR14"]

    if pd.isna(resistance) or pd.isna(atr):
        return None

    market_entry = float(next_day["open"])

    if market_entry < resistance:
        return None

    if market_entry > resistance + atr:
        return None

    # Slippage makes a buy entry slightly more expensive.
    entry = market_entry * (1 + slippage_pct)

    stop = float(signal["low"] - 0.25 * atr)

    # Estimate the stop execution after sell-side slippage.
    estimated_stop_exit = stop * (1 - slippage_pct)

    risk = entry - estimated_stop_exit

    if risk <= 0:
        return None

    target = entry + (risk * target_r)

    last_index = min(
        signal_index + max_holding,
        len(df) - 1
    )

    market_exit = None
    exit_date = None
    exit_reason = None
    exit_index = None

    for i in range(signal_index + 1, last_index + 1):
        candle = df.iloc[i]

        # Stop gap: use actual opening price.
        if candle["open"] <= stop:
            market_exit = float(candle["open"])
            exit_reason = "STOP GAP"
            exit_date = candle["date"]
            exit_index = i
            break

        # Target gap: use actual opening price,
        # which is better than the target for a long trade.
        if candle["open"] >= target:
            market_exit = float(candle["open"])
            exit_reason = "TARGET GAP"
            exit_date = candle["date"]
            exit_index = i
            break

        stop_hit = candle["low"] <= stop
        target_hit = candle["high"] >= target

        # Conservative assumption: stop first if both
        # stop and target are touched on the same day.
        if stop_hit:
            market_exit = stop
            exit_reason = "STOP LOSS"
            exit_date = candle["date"]
            exit_index = i
            break

        if target_hit:
            market_exit = target
            exit_reason = "TARGET"
            exit_date = candle["date"]
            exit_index = i
            break

    if market_exit is None:
        candle = df.iloc[last_index]
        market_exit = float(candle["close"])
        exit_date = candle["date"]
        exit_reason = "TIME EXIT"
        exit_index = last_index

    # Sell-side slippage reduces the actual exit price.
    exit_price = market_exit * (1 - slippage_pct)

    pnl_per_share = exit_price - entry

    return {
        "Entry Date": next_day["date"],
        "Market Entry Price": market_entry,
        "Entry Price": entry,
        "Stop Loss": stop,
        "Target": target,
        "Exit Date": exit_date,
        "Market Exit Price": market_exit,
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
    max_risk=500,
    slippage_pct=0.001,
    charges_pct=0.001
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
            target_r=target_r,
            slippage_pct=slippage_pct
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

        gross_pnl = (
            quantity * trade["P&L Per Share"]
        )

        trade["Total P&L"] = gross_pnl

        turnover = quantity * (
            trade["Entry Price"] + trade["Exit Price"]
        )

        estimated_charges = turnover * charges_pct

        trade["Estimated Charges"] = estimated_charges
        trade["Net P&L"] = gross_pnl - estimated_charges

        trades.append(trade)

        next_available_index = (
            i + trade["Holding Days"] + 1
        )

    return pd.DataFrame(trades)


def breakout_performance_report(trades):
    if trades is None or trades.empty:
        return {
            "Total Trades": 0,
            "Message": "No trades found"
        }

    # Use net P&L when available.
    pnl_column = (
        "Net P&L" if "Net P&L" in trades.columns
        else "Total P&L"
    )

    pnl = trades[pnl_column]

    winners = trades[pnl > 0]
    losers = trades[pnl < 0]

    gross_profit = winners[pnl_column].sum()
    gross_loss = abs(losers[pnl_column].sum())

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
        "Gross P&L": round(
            trades["Total P&L"].sum(), 2
        ),
        "Estimated Charges": round(
            trades["Estimated Charges"].sum(), 2
        ) if "Estimated Charges" in trades.columns else 0,
        "Net P&L": round(pnl.sum(), 2),
        "Average P&L": round(pnl.mean(), 2),
        "Profit Factor": round(profit_factor, 2),
        "Average Return R": round(
            trades["Return R"].mean(), 2
        ),
        "Maximum Drawdown": round(drawdown.min(), 2)
    }
