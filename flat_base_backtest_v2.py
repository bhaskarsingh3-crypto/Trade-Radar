

import pandas as pd
import numpy as np

from flat_base_quality_engine import (
    detect_flat_base_quality,
    prepare_quality_daily_data
)

from flat_base_ranking import build_ranked_watchlists


# ==========================================
# FLAT BASE BACKTEST V2
# Tests current Quality V3 + Ranking V5
# Does not modify the live scanner
# ==========================================

DEFAULT_HORIZONS = (5, 10, 20, 40)

DEFAULT_ROUND_TRIP_COST_PCT = 0.25

MIN_ACTUAL_REWARD_RISK = 2.0


# ==========================================
# DATA PREPARATION
# ==========================================

def prepare_stock_data(raw_df):

    if raw_df is None or raw_df.empty:
        return None

    df = prepare_quality_daily_data(raw_df)

    if df is None or df.empty:
        return None

    return (
        df.sort_values("Date")
        .drop_duplicates("Date", keep="last")
        .reset_index(drop=True)
    )


# ==========================================
# HISTORICAL SIGNAL GENERATION
# ==========================================

def get_daily_signal(
    symbol,
    historical_df
):

    if historical_df is None or historical_df.empty:
        return pd.DataFrame()

    result = detect_flat_base_quality(
        historical_df
    )

    if result is None or result.empty:
        return pd.DataFrame()

    result = result.copy()

    result["Symbol"] = symbol

    return result


# ==========================================
# ACTUAL ENTRY REWARD/RISK
# ==========================================

def validate_actual_entry(
    row,
    entry_price
):

    stop = pd.to_numeric(
        row.get("Stop Loss"),
        errors="coerce"
    )

    target = pd.to_numeric(
        row.get("T1 Target"),
        errors="coerce"
    )

    if pd.isna(stop) or pd.isna(target):
        return None

    if entry_price <= stop:
        return None

    if target <= entry_price:
        return None

    risk = entry_price - stop
    reward = target - entry_price

    if risk <= 0:
        return None

    return reward / risk


# ==========================================
# TRADE SIMULATION
# ==========================================

def simulate_trade(
    symbol,
    category,
    signal,
    stock_df,
    signal_index,
    horizon,
    round_trip_cost_pct
):

    entry_index = signal_index + 1

    if entry_index >= len(stock_df):
        return None

    entry_row = stock_df.iloc[entry_index]

    entry_price = float(entry_row["Open"])

    if (
        not np.isfinite(entry_price)
        or entry_price <= 0
    ):
        return None

    stop = float(signal["Stop Loss"])
    target = float(signal["T1 Target"])

    actual_rr = validate_actual_entry(
        signal,
        entry_price
    )

    if actual_rr is None:
        return None

    if actual_rr < MIN_ACTUAL_REWARD_RISK:
        return None

    exit_index = min(
        entry_index + horizon - 1,
        len(stock_df) - 1
    )

    exit_price = None
    exit_reason = None
    actual_exit_index = None

    # --------------------------------------
    # STOP LOSS CHECK
    # --------------------------------------

    for i in range(entry_index, exit_index + 1):

        candle = stock_df.iloc[i]

        day_open = float(candle["Open"])
        day_low = float(candle["Low"])

        # Gap below stop:
        # Conservative execution at opening price.

        if day_open <= stop:

            exit_price = day_open
            exit_reason = "STOP LOSS - GAP"
            actual_exit_index = i

            break

        # Normal stop touch.

        if day_low <= stop:

            exit_price = stop
            exit_reason = "STOP LOSS"
            actual_exit_index = i

            break

    # --------------------------------------
    # TIME-BASED EXIT
    # --------------------------------------

    if exit_price is None:

        exit_price = float(
            stock_df.iloc[exit_index]["Close"]
        )

        exit_reason = "HOLDING PERIOD COMPLETED"
        actual_exit_index = exit_index

    if (
        not np.isfinite(exit_price)
        or exit_price <= 0
    ):
        return None

    gross_return_pct = (
        (exit_price - entry_price)
        / entry_price
    ) * 100

    net_return_pct = (
        gross_return_pct
        - round_trip_cost_pct
    )

    risk_per_share = entry_price - stop

    gross_r = (
        (exit_price - entry_price)
        / risk_per_share
    )

    return {

        "Symbol": symbol,

        "Category": category,

        "Signal Date": signal["Signal Date"],

        "Entry Date": entry_row["Date"],

        "Exit Date": stock_df.iloc[
            actual_exit_index
        ]["Date"],

        "Base Duration Weeks": signal[
            "Base Duration Weeks"
        ],

        "Setup Score": signal["Setup Score"],

        "Breakout Status": signal["Breakout Status"],

        "Signal Close": signal["Daily Close"],

        "Entry Price": round(entry_price, 2),

        "Stop Loss": round(stop, 2),

        "T1 Target": round(target, 2),

        "T2 Target": round(
            float(signal["T2 Target"]), 2
        ),

        "Actual Entry Reward Risk": round(
            actual_rr, 2
        ),

        "Holding Horizon": horizon,

        "Exit Price": round(exit_price, 2),

        "Exit Reason": exit_reason,

        "Gross Return %": round(
            gross_return_pct, 3
        ),

        "Transaction Cost %": round(
            round_trip_cost_pct, 3
        ),

        "Net Return %": round(
            net_return_pct, 3
        ),

        "Gross R Multiple": round(
            gross_r, 3
        )
    }


# ==========================================
# PERFORMANCE REPORT
# ==========================================

def performance_report(trades):

    if trades is None or trades.empty:
        return pd.DataFrame()

    rows = []

    group_columns = [
        "Category",
        "Holding Horizon"
    ]

    for keys, group in trades.groupby(
        group_columns,
        dropna=False
    ):

        category, horizon = keys

        returns = group["Net Return %"].astype(float)

        wins = returns[returns > 0]
        losses = returns[returns < 0]

        gross_profit = wins.sum()
        gross_loss = abs(losses.sum())

        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss
        elif gross_profit > 0:
            profit_factor = np.inf
        else:
            profit_factor = 0

        equity = (
            1 + returns / 100
        ).cumprod()

        running_peak = equity.cummax()

        drawdown = (
            (equity / running_peak) - 1
        ) * 100

        rows.append({

            "Category": category,

            "Holding Horizon": horizon,

            "Trades": len(group),

            "Wins": len(wins),

            "Losses": len(losses),

            "Win Rate %": round(
                len(wins) / len(group) * 100, 2
            ),

            "Average Net Return %": round(
                returns.mean(), 3
            ),

            "Median Net Return %": round(
                returns.median(), 3
            ),

            "Average Win %": round(
                wins.mean(), 3
            ) if len(wins) else 0,

            "Average Loss %": round(
                losses.mean(), 3
            ) if len(losses) else 0,

            "Profit Factor": round(
                profit_factor, 3
            ),

            "Average Gross R": round(
                group["Gross R Multiple"].mean(), 3
            ),

            "Maximum Trade Drawdown %": round(
                drawdown.min(), 3
            )

        })

    return pd.DataFrame(rows)


# ==========================================
# HISTORICAL UNIVERSE BACKTEST
# ==========================================

def run_v5_historical_backtest(
    stock_data,
    horizons=DEFAULT_HORIZONS,
    round_trip_cost_pct=DEFAULT_ROUND_TRIP_COST_PCT
):

    prepared = {}
    failed_stocks = []

    print("\nPreparing historical stock data...")

    for symbol, raw_df in stock_data.items():

        try:

            df = prepare_stock_data(raw_df)

            if df is None:

                failed_stocks.append({
                    "Symbol": symbol,
                    "Error": "Insufficient or invalid history"
                })

                continue

            prepared[symbol] = df

            print(
                f"Prepared {symbol}: {len(df)} candles"
            )

        except Exception as error:

            failed_stocks.append({
                "Symbol": symbol,
                "Error": str(error)
            })

    if not prepared:

        return (
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(failed_stocks)
        )

    # --------------------------------------
    # COMMON HISTORICAL TRADING DATES
    # --------------------------------------

    all_dates = sorted(set(
        date
        for df in prepared.values()
        for date in df["Date"]
    ))

    trades_by_horizon = {
        horizon: []
        for horizon in horizons
    }

    # Track open trade exit dates.
    # Prevent overlapping trades in same stock
    # for each holding horizon.

    last_exit = {
        horizon: {}
        for horizon in horizons
    }

    print("\nStarting historical V5 simulation...")

    for date_number, signal_date in enumerate(
        all_dates,
        start=1
    ):

        daily_observations = []

        # ----------------------------------
        # Generate signals for every stock
        # on the same historical date.
        # ----------------------------------

        for symbol, df in prepared.items():

            available = df[
                df["Date"] <= signal_date
            ]

            if available.empty:
                continue

            latest_date = available.iloc[-1]["Date"]

            # Only use a stock if it has a candle
            # for this exact market date.

            if latest_date != signal_date:
                continue

            if len(available) < 350:
                continue

            try:

                observations = get_daily_signal(
                    symbol,
                    available
                )

                if not observations.empty:

                    daily_observations.append(
                        observations
                    )

            except Exception as error:

                failed_stocks.append({
                    "Symbol": symbol,
                    "Error": (
                        f"Signal error on {signal_date}: {error}"
                    )
                })

        if not daily_observations:
            continue

        universe_results = pd.concat(
            daily_observations,
            ignore_index=True
        )

        # ----------------------------------
        # Apply exact V5 ranking to the
        # complete available universe.
        # ----------------------------------

        try:

            scored, swing, positional = (
                build_ranked_watchlists(
                    universe_results
                )
            )

        except Exception as error:

            failed_stocks.append({
                "Symbol": "UNIVERSE",
                "Error": (
                    f"Ranking error on {signal_date}: {error}"
                )
            })

            continue

        selected = []

        if swing is not None and not swing.empty:

            temp = swing.copy()
            temp["Category"] = "SWING"
            selected.append(temp)

        if positional is not None and not positional.empty:

            temp = positional.copy()
            temp["Category"] = "POSITIONAL"
            selected.append(temp)

        if not selected:
            continue

        selected_buys = pd.concat(
            selected,
            ignore_index=True
        )

        selected_buys = selected_buys[
            selected_buys["Action"] == "BUY"
        ].copy()

        if selected_buys.empty:
            continue

        # ----------------------------------
        # Simulate selected BUY signals.
        # ----------------------------------

        for _, signal in selected_buys.iterrows():

            symbol = signal["Symbol"]

            if symbol not in prepared:
                continue

            stock_df = prepared[symbol]

            matching = stock_df.index[
                stock_df["Date"] == signal_date
            ]

            if len(matching) == 0:
                continue

            signal_index = int(matching[-1])

            for horizon in horizons:

                previous_exit = last_exit[
                    horizon
                ].get(symbol)

                if (
                    previous_exit is not None
                    and signal_date <= previous_exit
                ):
                    continue

                try:

                    trade = simulate_trade(
                        symbol=symbol,
                        category=signal["Category"],
                        signal=signal,
                        stock_df=stock_df,
                        signal_index=signal_index,
                        horizon=horizon,
                        round_trip_cost_pct=round_trip_cost_pct
                    )

                    if trade is None:
                        continue

                    trades_by_horizon[horizon].append(
                        trade
                    )

                    last_exit[horizon][symbol] = (
                        trade["Exit Date"]
                    )

                except Exception as error:

                    failed_stocks.append({
                        "Symbol": symbol,
                        "Error": (
                            f"Trade simulation error: {error}"
                        )
                    })

        if date_number % 50 == 0:

            print(
                f"Processed {date_number}/{len(all_dates)} "
                f"market dates"
            )

    # --------------------------------------
    # COMBINE RESULTS
    # --------------------------------------

    all_trades = []

    for horizon in horizons:

        if trades_by_horizon[horizon]:

            all_trades.append(
                pd.DataFrame(
                    trades_by_horizon[horizon]
                )
            )

    if all_trades:

        combined_trades = pd.concat(
            all_trades,
            ignore_index=True
        )

    else:

        combined_trades = pd.DataFrame()

    summary = performance_report(
        combined_trades
    )

    return (
        combined_trades,
        summary,
        pd.DataFrame(failed_stocks)
    )
