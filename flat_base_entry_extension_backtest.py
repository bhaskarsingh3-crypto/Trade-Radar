

import pandas as pd

from flat_base_backtest import (
    prepare_backtest_data,
    detect_historical_signals,
    STOP_MODELS,
    MIN_SIGNAL_HISTORY
)


# ==========================================
# FLAT BASE ENTRY EXTENSION EXPERIMENT
# VERSION 1
# ==========================================

DEFAULT_HORIZONS = (5, 10, 20, 40)

ROUND_TRIP_COST_PCT = 0.25

ENTRY_MODELS = {
    "MODEL A - NO RESTRICTION": None,
    "MODEL B - MAX 1 PCT": 1.0,
    "MODEL C - MAX 2 PCT": 2.0,
    "MODEL D - MAX 3 PCT": 3.0
}


# ==========================================
# 1. BACKTEST ENTRY EXTENSION MODELS
# ==========================================

def backtest_entry_extension(
    daily_df,
    horizons=DEFAULT_HORIZONS,
    round_trip_cost_pct=ROUND_TRIP_COST_PCT
):

    if not horizons:
        raise ValueError("At least one horizon is required.")

    if any(
        not isinstance(h, int) or h <= 0
        for h in horizons
    ):
        raise ValueError("Horizons must be positive integers.")

    if round_trip_cost_pct < 0:
        raise ValueError("Trading cost cannot be negative.")

    df = prepare_backtest_data(daily_df)

    if df is None:
        return pd.DataFrame()

    # Detect historical signals using the existing engine.
    signals = detect_historical_signals(df)

    if not signals:
        return pd.DataFrame()

    trades = []

    # Every entry model, stop model and horizon
    # has an independent trade sequence.

    for entry_model, max_extension in ENTRY_MODELS.items():

        for stop_model, atr_multiplier in STOP_MODELS.items():

            for horizon in horizons:

                next_available_index = MIN_SIGNAL_HISTORY

                for signal_index, setup in signals.items():

                    if signal_index < next_available_index:
                        continue

                    pivot = setup.get("Base High")
                    atr = setup.get("Daily ATR14")

                    if pivot is None or atr is None:
                        continue

                    if pd.isna(pivot) or pd.isna(atr):
                        continue

                    if pivot <= 0 or atr <= 0:
                        continue

                    # Entry on the next trading session's open.
                    entry_index = signal_index + 1

                    if entry_index >= len(df):
                        continue

                    entry_price = float(
                        df.iloc[entry_index]["Open"]
                    )

                    if entry_price <= 0:
                        continue

                    # Calculate actual entry extension
                    # relative to the historical base high.
                    extension_pct = (
                        (entry_price - float(pivot))
                        / float(pivot)
                        * 100
                    )

                    # Apply the selected entry restriction.
                    if (
                        max_extension is not None
                        and extension_pct > max_extension
                    ):
                        continue

                    stop_price = (
                        float(pivot)
                        - atr_multiplier * float(atr)
                    )

                    if stop_price <= 0:
                        continue

                    if stop_price >= entry_price:
                        continue

                    final_index = (
                        entry_index + horizon - 1
                    )

                    if final_index >= len(df):
                        continue

                    exit_price = None
                    exit_date = None
                    exit_reason = None
                    stopped_out = False
                    actual_holding_sessions = 0

                    # Check stop on every holding session.
                    for day_index in range(
                        entry_index,
                        final_index + 1
                    ):

                        candle = df.iloc[day_index]

                        session_open = float(
                            candle["Open"]
                        )

                        session_low = float(
                            candle["Low"]
                        )

                        # Gap-down stop.
                        if session_open <= stop_price:

                            exit_price = session_open
                            exit_date = candle["Date"]
                            exit_reason = "GAP STOP"
                            stopped_out = True

                            actual_holding_sessions = (
                                day_index - entry_index + 1
                            )

                            break

                        # Normal stop.
                        elif session_low <= stop_price:

                            exit_price = stop_price
                            exit_date = candle["Date"]
                            exit_reason = "STOP LOSS"
                            stopped_out = True

                            actual_holding_sessions = (
                                day_index - entry_index + 1
                            )

                            break

                    # Exit at the closing price after the
                    # selected holding period if not stopped.
                    if exit_price is None:

                        exit_candle = df.iloc[final_index]

                        exit_price = float(
                            exit_candle["Close"]
                        )

                        exit_date = exit_candle["Date"]
                        exit_reason = "TIME EXIT"

                        actual_holding_sessions = horizon

                    gross_return = (
                        (exit_price - entry_price)
                        / entry_price
                        * 100
                    )

                    net_return = (
                        gross_return - round_trip_cost_pct
                    )

                    trades.append({

                        "Entry Model": entry_model,

                        "Stop Model": stop_model,

                        "Holding Sessions": horizon,

                        "Signal Date": df.iloc[
                            signal_index
                        ]["Date"],

                        "Entry Date": df.iloc[
                            entry_index
                        ]["Date"],

                        "Exit Date": exit_date,

                        "Pattern": setup["Pattern"],

                        "Base Duration Weeks": setup[
                            "Base Duration Weeks"
                        ],

                        "Base High": round(
                            float(pivot), 2
                        ),

                        "Entry Price": round(
                            entry_price, 2
                        ),

                        "Entry Extension %": round(
                            extension_pct, 2
                        ),

                        "Stop Loss": round(
                            stop_price, 2
                        ),

                        "Exit Price": round(
                            exit_price, 2
                        ),

                        "Exit Reason": exit_reason,

                        "Stopped Out": stopped_out,

                        "Actual Holding Sessions": (
                            actual_holding_sessions
                        ),

                        "Daily Volume Ratio": setup[
                            "Daily Volume Ratio"
                        ],

                        "Gross Return %": round(
                            gross_return, 2
                        ),

                        "Trading Cost %": round(
                            round_trip_cost_pct, 2
                        ),

                        "Net Return %": round(
                            net_return, 2
                        ),

                        "Win": net_return > 0

                    })

                    # Prevent overlapping trades within
                    # this model and holding period.
                    if stopped_out:

                        next_available_index = (
                            day_index + 1
                        )

                    else:

                        next_available_index = (
                            final_index + 1
                        )

    return pd.DataFrame(trades)


# ==========================================
# 2. PERFORMANCE REPORT
# ==========================================

def entry_extension_performance_report(trades):

    if trades is None or trades.empty:
        return pd.DataFrame()

    results = []

    grouped = trades.groupby(
        [
            "Entry Model",
            "Stop Model",
            "Holding Sessions"
        ]
    )

    for (entry_model, stop_model, horizon), group in grouped:

        returns = group["Net Return %"]

        winning_trades = group[
            returns > 0
        ]

        losing_trades = group[
            returns <= 0
        ]

        gross_profit = winning_trades[
            "Net Return %"
        ].sum()

        gross_loss = abs(
            losing_trades[
                "Net Return %"
            ].sum()
        )

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else None
        )

        results.append({

            "Entry Model": entry_model,

            "Stop Model": stop_model,

            "Holding Sessions": horizon,

            "Total Trades": len(group),

            "Stopped Out": int(
                group["Stopped Out"].sum()
            ),

            "Winning Trades": len(
                winning_trades
            ),

            "Losing Trades": len(
                losing_trades
            ),

            "Win Rate %": round(
                len(winning_trades)
                / len(group)
                * 100,
                2
            ),

            "Average Return %": round(
                returns.mean(),
                2
            ),

            "Average Win %": (
                round(
                    winning_trades[
                        "Net Return %"
                    ].mean(),
                    2
                )
                if not winning_trades.empty
                else 0
            ),

            "Average Loss %": (
                round(
                    losing_trades[
                        "Net Return %"
                    ].mean(),
                    2
                )
                if not losing_trades.empty
                else 0
            ),

            "Profit Factor": (
                round(profit_factor, 2)
                if profit_factor is not None
                else None
            )

        })

    return pd.DataFrame(results)
