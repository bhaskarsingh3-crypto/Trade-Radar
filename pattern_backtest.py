

import pandas as pd
import numpy as np

from pattern_engine import prepare_pattern_data, detect_vcp


# ==========================================
# VCP HISTORICAL BACKTEST
# VERSION 1
# ==========================================

DEFAULT_HORIZONS = (3, 5, 10)
MIN_HISTORY = 70


def backtest_vcp(
    daily_df,
    horizons=DEFAULT_HORIZONS,
    round_trip_cost_pct=0.0
):
    """
    Tests confirmed VCP breakout candidates.

    Signal:
        Detected using completed candle data only.

    Entry:
        Next trading session's Open.

    Exit:
        Closing price after 3, 5 or 10 sessions.

    MFE:
        Maximum favourable movement during the period.

    MAE:
        Maximum adverse movement during the period.

    round_trip_cost_pct:
        Optional estimated total entry + exit cost
        as a percentage of entry price.

    Returns:
        DataFrame containing individual trades.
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

    # Standardise data once and use the same cleaned
    # dataset for all signal and price calculations.
    prepared = prepare_pattern_data(daily_df)

    if prepared is None:
        return pd.DataFrame()

    df = prepared.copy().reset_index(drop=True)

    max_horizon = max(horizons)

    if len(df) < MIN_HISTORY + max_horizon:
        return pd.DataFrame()

    trades = []
    # Each signal uses only data available up to that date.
    for signal_index in range(
        MIN_HISTORY - 1,
        len(prepared) - max_horizon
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

        # Only test volume-confirmed breakout candidates.
        if signal["Status"] != "BREAKOUT CANDIDATE - CONFIRMED":
            continue

        # Entry is next session's Open.
        entry_index = signal_index + 1

        entry_price = float(
            prepared.iloc[entry_index]["Open"]
        )

        if not np.isfinite(entry_price) or entry_price <= 0:
            continue

        signal_date = (
            df.iloc[signal_index]["Date"]
            if "Date" in df.columns
            else signal_index
        )

        entry_date = (
            df.iloc[entry_index]["Date"]
            if "Date" in df.columns
            else entry_index
        )

        # Store a separate result for each holding period.
        for horizon in horizons:

            future = prepared.iloc[
                entry_index:entry_index + horizon

def backtest_vcp(
    daily_df,
    horizons=DEFAULT_HORIZONS,
    round_trip_cost_pct=0.0,
    signal_cooldown_sessions=10
):
    """
    Tests confirmed VCP breakout candidates.

    Signal:
        Detected using completed candle data only.

    Entry:
        Next trading session's Open.

    Exit:
        Closing price after each holding period.

    Duplicate control:
        Ignores repeated confirmed signals during
        the cooldown period after an accepted signal.

    MFE:
        Maximum favourable movement during the period.

    MAE:
        Maximum adverse movement during the period.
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

    # Standardise data once.
    prepared = prepare_pattern_data(daily_df)

    if prepared is None:
        return pd.DataFrame()

    df = prepared.copy().reset_index(drop=True)

    max_horizon = max(horizons)

    if len(df) < MIN_HISTORY + max_horizon:
        return pd.DataFrame()

    trades = []

    # Track the last accepted VCP signal.
    last_signal_index = None

    # Each signal uses only data available up to that date.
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

        # Only test volume-confirmed breakout candidates.
        if signal["Status"] != "BREAKOUT CANDIDATE - CONFIRMED":
            continue

        # Ignore repeated signals during cooldown.
        if last_signal_index is not None:

            sessions_since_last_signal = (
                signal_index - last_signal_index
            )

            if sessions_since_last_signal < signal_cooldown_sessions:
                continue

        # Entry is next session's Open.
        entry_index = signal_index + 1

        entry_price = float(
            df.iloc[entry_index]["Open"]
        )

        if not np.isfinite(entry_price) or entry_price <= 0:
            continue

        signal_date = (
            df.iloc[signal_index]["Date"]
            if "Date" in df.columns
            else signal_index
        )

        entry_date = (
            df.iloc[entry_index]["Date"]
            if "Date" in df.columns
            else entry_index
        )

        # Accept this signal and start cooldown.
        last_signal_index = signal_index

        # Store a separate result for each holding period.
        for horizon in horizons:

            future = df.iloc[
                entry_index:entry_index + horizon
            ]

            if len(future) != horizon:
                continue

            exit_price = float(
                future.iloc[-1]["Close"]
            )

            highest_price = float(
                future["High"].max()
            )

            lowest_price = float(
                future["Low"].min()
            )

            gross_return = (
                (exit_price - entry_price)
                / entry_price
                * 100
            )

            net_return = (
                gross_return - round_trip_cost_pct
            )

            mfe = (
                (highest_price - entry_price)
                / entry_price
                * 100
            )

            mae = (
                (lowest_price - entry_price)
                / entry_price
                * 100
            )

            trades.append({
                "Pattern": "VCP",
                "Signal Date": signal_date,
                "Entry Date": entry_date,
                "Entry Price": round(entry_price, 2),
                "Pivot": signal["Pivot"],
                "Volume Ratio": signal["Volume Ratio"],
                "Holding Sessions": horizon,
                "Exit Price": round(exit_price, 2),
                "Gross Return %": round(gross_return, 2),
                "Estimated Cost %": round(
                    round_trip_cost_pct, 3
                ),
                "Net Return %": round(net_return, 2),
                "MFE %": round(mfe, 2),
                "MAE %": round(mae, 2)
            })

    return pd.DataFrame(trades)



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

    for horizon, group in trades.groupby(
        "Holding Sessions"
    ):

        returns = pd.to_numeric(
            group["Net Return %"],
            errors="coerce"
        ).dropna()

        if returns.empty:
            continue

        winners = returns[returns > 0]
        losers = returns[returns < 0]

        win_rate = (
            len(winners) / len(returns) * 100
        )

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

        reports.append({
            "Holding Sessions": int(horizon),
            "Total Trades": len(returns),
            "Winning Trades": len(winners),
            "Losing Trades": len(losers),
            "Win Rate %": round(win_rate, 2),
            "Average Return %": round(
                returns.mean(), 2
            ),
            "Average Win %": round(
                average_win, 2
            ),
            "Average Loss %": round(
                average_loss, 2
            ),
            "Profit Factor": round(
                profit_factor, 2
            ),
            "Average MFE %": round(
                group["MFE %"].mean(), 2
            ),
            "Average MAE %": round(
                group["MAE %"].mean(), 2
            )
        })

    return pd.DataFrame(reports)


# ==========================================
# EXAMPLE USAGE
# ==========================================

if __name__ == "__main__":

    print(
        "VCP backtest module loaded successfully."
    )

    print(
        "Import backtest_vcp() and "
        "vcp_performance_report() to test "
        "historical stock data."
    )
