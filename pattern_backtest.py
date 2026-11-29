
import pandas as pd
import numpy as np

from pattern_engine import prepare_pattern_data, detect_vcp


# ==========================================
# VCP HISTORICAL BACKTEST
# VERSION 4 - STOP-LOSS DIAGNOSTICS
# ==========================================

DEFAULT_HORIZONS = (3, 5, 10)
MIN_HISTORY = 70

STOP_MODELS = {
    "MODEL A - 0.5 ATR": 0.5,
    "MODEL B - 1.0 ATR": 1.0
}


def backtest_vcp(
    daily_df,
    horizons=DEFAULT_HORIZONS,
    round_trip_cost_pct=0.0,
    signal_cooldown_sessions=10
):
    """
    Tests confirmed VCP breakouts with two ATR stop models.

    Entry: Next session Open.
    Stop A: Structure Low - 0.5 ATR.
    Stop B: Structure Low - 1.0 ATR.
    Exit: Stop hit or holding-period close.
    """

    if daily_df is None or daily_df.empty:
        return pd.DataFrame()

    if not isinstance(horizons, (tuple, list)):
        raise ValueError("Horizons must be a tuple or list.")

    horizons = tuple(sorted(set(int(x) for x in horizons)))

    if not horizons or any(x <= 0 for x in horizons):
        raise ValueError("Horizons must contain positive integers.")

    if round_trip_cost_pct < 0:
        raise ValueError("Trading costs cannot be negative.")

    if (
        not isinstance(signal_cooldown_sessions, int)
        or signal_cooldown_sessions < 0
    ):
        raise ValueError(
            "Signal cooldown must be a non-negative integer."
        )

    prepared = prepare_pattern_data(daily_df)

    if prepared is None:
        return pd.DataFrame()

    df = prepared.copy().reset_index(drop=True)

    max_horizon = max(horizons)

    if len(df) < MIN_HISTORY + max_horizon:
        return pd.DataFrame()

    trades = []
    last_signal_index = None

    # =====================================
    # EXCLUSION DIAGNOSTICS
    # =====================================

    confirmed_signals = 0
    cooldown_skipped = 0
    invalid_entry_price = 0
    invalid_signal_values = 0
    no_valid_stops = 0
    accepted_signals = 0

    model_stop_counts = {
        model: 0 for model in STOP_MODELS
    }

    # =====================================
    # HISTORICAL SIGNAL SCAN
    # =====================================

    for signal_index in range(
        MIN_HISTORY - 1,
        len(df) - max_horizon
    ):

        historical_data = df.iloc[
            :signal_index + 1
        ].copy()

        pattern_data = prepare_pattern_data(
            historical_data
        )

        if pattern_data is None:
            continue

        try:
            signal = detect_vcp(pattern_data)
        except (ValueError, TypeError, KeyError, IndexError):
            continue

        if signal is None:
            continue

        if signal.get("Status") != "BREAKOUT CANDIDATE - CONFIRMED":
            continue

        confirmed_signals += 1

        # Cooldown check
        if last_signal_index is not None:

            if (
                signal_index - last_signal_index
                < signal_cooldown_sessions
            ):
                cooldown_skipped += 1
                continue

        entry_index = signal_index + 1
        entry_candle = df.iloc[entry_index]

        # Entry price
        try:
            entry_price = float(entry_candle["Open"])
        except (TypeError, ValueError):
            invalid_entry_price += 1
            continue

        if not np.isfinite(entry_price) or entry_price <= 0:
            invalid_entry_price += 1
            continue

        # Signal values
        try:
            structure_low = float(signal["Structure Low"])
            atr = float(signal["ATR14"])
            pivot = float(signal["Pivot"])

        except (KeyError, TypeError, ValueError):
            invalid_signal_values += 1
            continue

        if (
            not np.isfinite(structure_low)
            or not np.isfinite(atr)
            or not np.isfinite(pivot)
            or structure_low <= 0
            or atr <= 0
        ):
            invalid_signal_values += 1
            continue

        # =================================
        # CALCULATE BOTH STOP MODELS
        # =================================

        valid_stops = {}

        for model_name, atr_multiplier in STOP_MODELS.items():

            stop_price = (
                structure_low - atr_multiplier * atr
            )

            if (
                np.isfinite(stop_price)
                and 0 < stop_price < entry_price
            ):
                valid_stops[model_name] = round(
                    stop_price, 2
                )

        if not valid_stops:
            no_valid_stops += 1
            continue

        signal_date = (
            df.iloc[signal_index]["Date"]
            if "Date" in df.columns
            else signal_index
        )

        entry_date = (
            entry_candle["Date"]
            if "Date" in df.columns
            else entry_index
        )

        last_signal_index = signal_index
        accepted_signals += 1

        # =================================
        # TEST EACH VALID STOP MODEL
        # =================================

        for model_name, stop_price in valid_stops.items():

            model_stop_counts[model_name] += 1

            for horizon in horizons:

                future = df.iloc[
                    entry_index:entry_index + horizon
                ].copy()

                if len(future) != horizon:
                    continue

                exit_price = float(
                    future.iloc[-1]["Close"]
                )

                exit_date = (
                    future.iloc[-1]["Date"]
                    if "Date" in future.columns
                    else entry_index + horizon - 1
                )

                exit_reason = "TIME EXIT"
                stopped_out = False

                # Check stop-loss candle by candle
                for position, (_, candle) in enumerate(
                    future.iterrows()
                ):

                    candle_open = float(candle["Open"])
                    candle_low = float(candle["Low"])

                    # Gap below stop
                    if candle_open <= stop_price:

                        exit_price = candle_open
                        exit_reason = "GAP STOP"
                        stopped_out = True

                    # Intraday stop hit
                    elif candle_low <= stop_price:

                        exit_price = stop_price
                        exit_reason = "STOP LOSS"
                        stopped_out = True

                    else:
                        continue

                    exit_date = (
                        candle["Date"]
                        if "Date" in future.columns
                        else entry_index + position
                    )

                    future = future.iloc[:position + 1]
                    break

                highest_price = float(
                    future["High"].max()
                )

                lowest_price = float(
                    future["Low"].min()
                )

                gross_return = (
                    (exit_price - entry_price)
                    / entry_price * 100
                )

                net_return = (
                    gross_return - round_trip_cost_pct
                )

                mfe = (
                    (highest_price - entry_price)
                    / entry_price * 100
                )

                mae = (
                    (lowest_price - entry_price)
                    / entry_price * 100
                )

                trades.append({
                    "Pattern": "VCP",
                    "Stop Model": model_name,
                    "Signal Date": signal_date,
                    "Entry Date": entry_date,
                    "Entry Price": round(entry_price, 2),
                    "Pivot": round(pivot, 2),
                    "Structure Low": round(structure_low, 2),
                    "ATR14": round(atr, 2),
                    "Stop Loss": stop_price,
                    "Stop Risk %": round(
                        (entry_price - stop_price)
                        / entry_price * 100, 2
                    ),
                    "Volume Ratio": signal.get("Volume Ratio"),
                    "Holding Sessions": horizon,
                    "Exit Date": exit_date,
                    "Exit Price": round(exit_price, 2),
                    "Exit Reason": exit_reason,
                    "Stopped Out": stopped_out,
                    "Gross Return %": round(gross_return, 2),
                    "Estimated Cost %": round(
                        round_trip_cost_pct, 3
                    ),
                    "Net Return %": round(net_return, 2),
                    "MFE %": round(mfe, 2),
                    "MAE %": round(mae, 2)
                })

    # =====================================
    # PRINT DIAGNOSTIC SUMMARY
    # =====================================

    print("\n========== VCP EXCLUSION DIAGNOSTICS ==========")

    print(f"Confirmed signals detected: {confirmed_signals}")
    print(f"Skipped by cooldown: {cooldown_skipped}")
    print(f"Invalid entry prices: {invalid_entry_price}")
    print(f"Invalid structure / ATR / pivot: {invalid_signal_values}")
    print(f"Rejected because both stops invalid: {no_valid_stops}")
    print(f"Accepted signals: {accepted_signals}")

    print("\nValid stop counts:")

    for model_name, count in model_stop_counts.items():
        print(f"{model_name}: {count}")

    print(f"\nTotal trade records generated: {len(trades)}")

    print("================================================\n")

        result = pd.DataFrame(trades)

    result.attrs["diagnostics"] = {
        "confirmed_signals": confirmed_signals,
        "cooldown_skipped": cooldown_skipped,
        "invalid_entry_price": invalid_entry_price,
        "invalid_signal_values": invalid_signal_values,
        "no_valid_stops": no_valid_stops,
        "accepted_signals": accepted_signals
    }

    return result


# ==========================================
# VCP PERFORMANCE REPORT
# ==========================================

def vcp_performance_report(trades):

    if trades is None or trades.empty:
        return pd.DataFrame()

    required = [
        "Holding Sessions",
        "Net Return %",
        "MFE %",
        "MAE %"
    ]

    if not all(col in trades.columns for col in required):
        return pd.DataFrame()

    reports = []

    group_columns = ["Holding Sessions"]

    if "Stop Model" in trades.columns:
        group_columns = [
            "Stop Model",
            "Holding Sessions"
        ]

    for group_key, group in trades.groupby(group_columns):

        if len(group_columns) == 2:
            model_name, horizon = group_key
        else:
            horizon = group_key
            model_name = "NO STOP MODEL"

        returns = pd.to_numeric(
            group["Net Return %"],
            errors="coerce"
        ).dropna()

        if returns.empty:
            continue

        winners = returns[returns > 0]
        losers = returns[returns < 0]

        win_rate = len(winners) / len(returns) * 100

        average_win = (
            winners.mean() if not winners.empty else 0
        )

        average_loss = (
            abs(losers.mean()) if not losers.empty else 0
        )

        if average_loss > 0:
            profit_factor = (
                winners.sum() / abs(losers.sum())
            )
        else:
            profit_factor = (
                float("inf") if not winners.empty else 0
            )

        stopped_count = (
            int(group["Stopped Out"].sum())
            if "Stopped Out" in group.columns
            else 0
        )

        reports.append({
            "Stop Model": model_name,
            "Holding Sessions": int(horizon),
            "Total Trades": len(returns),
            "Stopped Out": stopped_count,
            "Winning Trades": len(winners),
            "Losing Trades": len(losers),
            "Win Rate %": round(win_rate, 2),
            "Average Return %": round(returns.mean(), 2),
            "Average Win %": round(average_win, 2),
            "Average Loss %": round(average_loss, 2),
            "Profit Factor": round(profit_factor, 2),
            "Average MFE %": round(
                group["MFE %"].mean(), 2
            ),
            "Average MAE %": round(
                group["MAE %"].mean(), 2
            )
        })

    return pd.DataFrame(reports)


if __name__ == "__main__":

    print("VCP backtest module loaded successfully.")
    print("Stop-loss comparison: 0.5 ATR vs 1.0 ATR.")
