
import pandas as pd

from flat_base_quality_engine import (
    detect_flat_base_quality,
    BASE_LENGTHS_WEEKS
)


# ==========================================
# FLAT BASE QUALITY BACKTEST
# PHASE 1
# Independent research module
# ==========================================

DEFAULT_HORIZONS = (5, 10, 20, 40)

STOP_MODELS = {
    "MODEL A - 0.5 ATR": 0.5,
    "MODEL B - 1.0 ATR": 1.0
}

MIN_SIGNAL_HISTORY = 350


# ==========================================
# 1. PREPARE BACKTEST DATA
# ==========================================

def prepare_quality_backtest_data(daily_df):

    if daily_df is None or daily_df.empty:
        return None

    df = daily_df.copy()

    column_map = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    required = [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]

    if not all(col in column_map for col in required):
        return None

    rename_map = {
        column_map[col]: col.title()
        for col in required
    }

    df = df.rename(columns=rename_map)

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    if df["Date"].dt.tz is not None:
        df["Date"] = (
            df["Date"]
            .dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
        )

    for col in [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]
    )

    df = df.sort_values("Date")

    df = df.drop_duplicates(
        subset=["Date"],
        keep="last"
    ).reset_index(drop=True)

    df = df[
        (df["Open"] > 0)
        & (df["High"] > 0)
        & (df["Low"] > 0)
        & (df["Close"] > 0)
        & (df["Volume"] >= 0)
    ].reset_index(drop=True)

    # Exclude today's potentially incomplete candle.
    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).tz_localize(None).normalize()

    df = df[
        df["Date"].dt.normalize() < today
    ].reset_index(drop=True)

    if len(df) < MIN_SIGNAL_HISTORY + 1:
        return None

    return df


# ==========================================
# 2. DETECT HISTORICAL QUALITY SIGNALS
# ==========================================

def detect_historical_quality_signals(df):

    signals = {}

    print(
        "\nDetecting historical Flat Base quality signals..."
    )

    total_days = max(
        len(df) - MIN_SIGNAL_HISTORY - 1,
        0
    )

    for signal_index in range(
        MIN_SIGNAL_HISTORY,
        len(df) - 1
    ):

        historical_data = df.iloc[
            :signal_index + 1
        ]

        setups = detect_flat_base_quality(
            historical_data
        )

        if setups is not None and not setups.empty:

            # Only confirmed breakouts are eligible
            # for simulated entries in Phase 1.
            confirmed = setups[
                setups["Breakout Status"]
                == "BREAKOUT CONFIRMED"
            ]

            if not confirmed.empty:

                signals[signal_index] = (
                    confirmed.to_dict("records")
                )

        completed = (
            signal_index - MIN_SIGNAL_HISTORY + 1
        )

        if completed % 100 == 0:

            print(
                f"Signal detection: "
                f"{completed}/{total_days} days"
            )

    total_setups = sum(
        len(items)
        for items in signals.values()
    )

    print(
        "Historical breakout dates:",
        len(signals)
    )

    print(
        "Confirmed base observations:",
        total_setups
    )

    return signals


# ==========================================
# 3. BACKTEST QUALITY OBSERVATIONS
# ==========================================

def backtest_flat_base_quality(
    daily_df,
    horizons=DEFAULT_HORIZONS,
    round_trip_cost_pct=0.25
):

    if not horizons:
        raise ValueError(
            "At least one horizon is required."
        )

    if any(
        not isinstance(h, int) or h <= 0
        for h in horizons
    ):
        raise ValueError(
            "Horizons must be positive integers."
        )

    if round_trip_cost_pct < 0:
        raise ValueError(
            "Trading cost cannot be negative."
        )

    df = prepare_quality_backtest_data(
        daily_df
    )

    if df is None:
        return pd.DataFrame()

    # Detect each historical signal date once.
    signals = detect_historical_quality_signals(
        df
    )

    if not signals:
        return pd.DataFrame()

    trades = []

    # Each duration, stop and horizon is an
    # independent simulated strategy sequence.
    #
    # Different base durations on the same date
    # are separate observations, not independent
    # market events.

    for base_length in BASE_LENGTHS_WEEKS:

        for model_name, atr_multiplier in STOP_MODELS.items():

            for horizon in horizons:

                next_available_index = (
                    MIN_SIGNAL_HISTORY
                )

                for signal_index, setups in signals.items():

                    if signal_index < next_available_index:
                        continue

                    # Select this duration only.
                    matching_setups = [
                        setup
                        for setup in setups
                        if setup.get(
                            "Base Duration Weeks"
                        ) == base_length
                    ]

                    if not matching_setups:
                        continue

                    # There should be only one observation
                    # for each duration on a signal date.
                    setup = matching_setups[0]

                    pivot = setup.get("Base High")
                    atr = setup.get("Daily ATR14")

                    if pivot is None or atr is None:
                        continue

                    if pd.isna(pivot) or pd.isna(atr):
                        continue

                    if pivot <= 0 or atr <= 0:
                        continue

                    # Entry on the next session's open.
                    entry_index = signal_index + 1

                    entry_price = float(
                        df.iloc[entry_index]["Open"]
                    )

                    stop_price = (
                        float(pivot)
                        - atr_multiplier * float(atr)
                    )

                    if entry_price <= 0 or stop_price <= 0:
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

                    # Check stop on every trading session.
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

                    # Time-based exit.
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

                    trade = {

                        "Stop Model": model_name,

                        "Holding Sessions": horizon,

                        "Signal Date": df.iloc[
                            signal_index
                        ]["Date"],

                        "Entry Date": df.iloc[
                            entry_index
                        ]["Date"],

                        "Exit Date": exit_date,

                        "Pattern": "FLAT BASE",

                        "Base Duration Weeks": base_length,

                        "Base Duration Category": setup[
                            "Base Duration Category"
                        ],

                        "Base High": round(
                            float(pivot), 2
                        ),

                        "Base Low": setup["Base Low"],

                        "Base Width %": setup[
                            "Base Width %"
                        ],

                        "Base Position %": setup[
                            "Base Position %"
                        ],

                        "Volume Contraction %": setup[
                            "Volume Contraction %"
                        ],

                        "Progressive Tightening %": setup[
                            "Progressive Tightening %"
                        ],

                        "Daily Volume Ratio": setup[
                            "Daily Volume Ratio"
                        ],

                        "Entry Price": round(
                            entry_price, 2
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
                    }

                    trades.append(trade)

                    # Prevent overlapping trades within
                    # this duration/model/horizon sequence.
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
# 4. QUALITY PERFORMANCE REPORT
# ==========================================

def flat_base_quality_performance_report(trades):

    if trades is None or trades.empty:
        return pd.DataFrame()

    results = []

    grouped = trades.groupby(
        [
            "Base Duration Weeks",
            "Stop Model",
            "Holding Sessions"
        ]
    )

    for (
        base_length,
        model,
        horizon
    ), group in grouped:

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

            "Base Duration Weeks": base_length,

            "Stop Model": model,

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
            ),

            "Average Base Width %": round(
                group["Base Width %"].mean(),
                2
            ),

            "Average Volume Contraction %": (
                round(
                    group["Volume Contraction %"].mean(),
                    2
                )
                if group["Volume Contraction %"].notna().any()
                else None
            ),

            "Average Progressive Tightening %": (
                round(
                    group["Progressive Tightening %"].mean(),
                    2
                )
                if group[
                    "Progressive Tightening %"
                ].notna().any()
                else None
            )

        })

    return pd.DataFrame(results)


# ==========================================
# 5. QUALITY BUCKET REPORT
# ==========================================


import pandas as pd

from flat_base_quality_engine import (
    detect_flat_base_quality,
    BASE_LENGTHS_WEEKS
)


# ==========================================
# FLAT BASE QUALITY BACKTEST
# PHASE 1
# Independent research module
# ==========================================

DEFAULT_HORIZONS = (5, 10, 20, 40)

STOP_MODELS = {
    "MODEL A - 0.5 ATR": 0.5,
    "MODEL B - 1.0 ATR": 1.0
}

MIN_SIGNAL_HISTORY = 350


# ==========================================
# 1. PREPARE BACKTEST DATA
# ==========================================

def prepare_quality_backtest_data(daily_df):

    if daily_df is None or daily_df.empty:
        return None

    df = daily_df.copy()

    column_map = {
        str(col).strip().lower(): col
        for col in df.columns
    }

    required = [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume"
    ]

    if not all(col in column_map for col in required):
        return None

    rename_map = {
        column_map[col]: col.title()
        for col in required
    }

    df = df.rename(columns=rename_map)

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    if df["Date"].dt.tz is not None:
        df["Date"] = (
            df["Date"]
            .dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None)
        )

    for col in [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "Date",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume"
        ]
    )

    df = df.sort_values("Date")

    df = df.drop_duplicates(
        subset=["Date"],
        keep="last"
    ).reset_index(drop=True)

    df = df[
        (df["Open"] > 0)
        & (df["High"] > 0)
        & (df["Low"] > 0)
        & (df["Close"] > 0)
        & (df["Volume"] >= 0)
    ].reset_index(drop=True)

    # Exclude today's potentially incomplete candle.
    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).tz_localize(None).normalize()

    df = df[
        df["Date"].dt.normalize() < today
    ].reset_index(drop=True)

    if len(df) < MIN_SIGNAL_HISTORY + 1:
        return None

    return df


# ==========================================
# 2. DETECT HISTORICAL QUALITY SIGNALS
# ==========================================

def detect_historical_quality_signals(df):

    signals = {}

    print(
        "\nDetecting historical Flat Base quality signals..."
    )

    total_days = max(
        len(df) - MIN_SIGNAL_HISTORY - 1,
        0
    )

    for signal_index in range(
        MIN_SIGNAL_HISTORY,
        len(df) - 1
    ):

        historical_data = df.iloc[
            :signal_index + 1
        ]

        setups = detect_flat_base_quality(
            historical_data
        )

        if setups is not None and not setups.empty:

            # Only confirmed breakouts are eligible
            # for simulated entries in Phase 1.
            confirmed = setups[
                setups["Breakout Status"]
                == "BREAKOUT CONFIRMED"
            ]

            if not confirmed.empty:

                signals[signal_index] = (
                    confirmed.to_dict("records")
                )

        completed = (
            signal_index - MIN_SIGNAL_HISTORY + 1
        )

        if completed % 100 == 0:

            print(
                f"Signal detection: "
                f"{completed}/{total_days} days"
            )

    total_setups = sum(
        len(items)
        for items in signals.values()
    )

    print(
        "Historical breakout dates:",
        len(signals)
    )

    print(
        "Confirmed base observations:",
        total_setups
    )

    return signals


# ==========================================
# 3. BACKTEST QUALITY OBSERVATIONS
# ==========================================

def backtest_flat_base_quality(
    daily_df,
    horizons=DEFAULT_HORIZONS,
    round_trip_cost_pct=0.25
):

    if not horizons:
        raise ValueError(
            "At least one horizon is required."
        )

    if any(
        not isinstance(h, int) or h <= 0
        for h in horizons
    ):
        raise ValueError(
            "Horizons must be positive integers."
        )

    if round_trip_cost_pct < 0:
        raise ValueError(
            "Trading cost cannot be negative."
        )

    df = prepare_quality_backtest_data(
        daily_df
    )

    if df is None:
        return pd.DataFrame()

    # Detect each historical signal date once.
    signals = detect_historical_quality_signals(
        df
    )

    if not signals:
        return pd.DataFrame()

    trades = []

    # Each duration, stop and horizon is an
    # independent simulated strategy sequence.
    #
    # Different base durations on the same date
    # are separate observations, not independent
    # market events.

    for base_length in BASE_LENGTHS_WEEKS:

        for model_name, atr_multiplier in STOP_MODELS.items():

            for horizon in horizons:

                next_available_index = (
                    MIN_SIGNAL_HISTORY
                )

                for signal_index, setups in signals.items():

                    if signal_index < next_available_index:
                        continue

                    # Select this duration only.
                    matching_setups = [
                        setup
                        for setup in setups
                        if setup.get(
                            "Base Duration Weeks"
                        ) == base_length
                    ]

                    if not matching_setups:
                        continue

                    # There should be only one observation
                    # for each duration on a signal date.
                    setup = matching_setups[0]

                    pivot = setup.get("Base High")
                    atr = setup.get("Daily ATR14")

                    if pivot is None or atr is None:
                        continue

                    if pd.isna(pivot) or pd.isna(atr):
                        continue

                    if pivot <= 0 or atr <= 0:
                        continue

                    # Entry on the next session's open.
                    entry_index = signal_index + 1

                    entry_price = float(
                        df.iloc[entry_index]["Open"]
                    )

                    stop_price = (
                        float(pivot)
                        - atr_multiplier * float(atr)
                    )

                    if entry_price <= 0 or stop_price <= 0:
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

                    # Check stop on every trading session.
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

                    # Time-based exit.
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

                    trade = {

                        "Stop Model": model_name,

                        "Holding Sessions": horizon,

                        "Signal Date": df.iloc[
                            signal_index
                        ]["Date"],

                        "Entry Date": df.iloc[
                            entry_index
                        ]["Date"],

                        "Exit Date": exit_date,

                        "Pattern": "FLAT BASE",

                        "Base Duration Weeks": base_length,

                        "Base Duration Category": setup[
                            "Base Duration Category"
                        ],

                        "Base High": round(
                            float(pivot), 2
                        ),

                        "Base Low": setup["Base Low"],

                        "Base Width %": setup[
                            "Base Width %"
                        ],

                        "Base Position %": setup[
                            "Base Position %"
                        ],

                        "Volume Contraction %": setup[
                            "Volume Contraction %"
                        ],

                        "Progressive Tightening %": setup[
                            "Progressive Tightening %"
                        ],

                        "Daily Volume Ratio": setup[
                            "Daily Volume Ratio"
                        ],

                        "Entry Price": round(
                            entry_price, 2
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
                    }

                    trades.append(trade)

                    # Prevent overlapping trades within
                    # this duration/model/horizon sequence.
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
# 4. QUALITY PERFORMANCE REPORT
# ==========================================

def flat_base_quality_performance_report(trades):

    if trades is None or trades.empty:
        return pd.DataFrame()

    results = []

    grouped = trades.groupby(
        [
            "Base Duration Weeks",
            "Stop Model",
            "Holding Sessions"
        ]
    )

    for (
        base_length,
        model,
        horizon
    ), group in grouped:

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

            "Base Duration Weeks": base_length,

            "Stop Model": model,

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
            ),

            "Average Base Width %": round(
                group["Base Width %"].mean(),
                2
            ),

            "Average Volume Contraction %": (
                round(
                    group["Volume Contraction %"].mean(),
                    2
                )
                if group["Volume Contraction %"].notna().any()
                else None
            ),

            "Average Progressive Tightening %": (
                round(
                    group["Progressive Tightening %"].mean(),
                    2
                )
                if group[
                    "Progressive Tightening %"
                ].notna().any()
                else None
            )

        })

    return pd.DataFrame(results)


# ==========================================
# 5. QUALITY BUCKET REPORT
# ==========================================


def flat_base_quality_bucket_report(trades):

    if trades is None or trades.empty:
        return pd.DataFrame()

    df = trades.copy()

    # Base width categories.
    df["Width Category"] = pd.cut(
        df["Base Width %"],
        bins=[0, 5, 8, 10, 12, 15, float("inf")],
        labels=[
            "UP TO 5%",
            "5-8%",
            "8-10%",
            "10-12%",
            "12-15%",
            "ABOVE 15%"
        ],
        include_lowest=True
    )

    # Volume contraction categories.
    df["Volume Category"] = pd.cut(
        df["Volume Contraction %"],
        bins=[
            -float("inf"),
            0,
            10,
            25,
            float("inf")
        ],
        labels=[
            "VOLUME INCREASED",
            "0-10% CONTRACTION",
            "10-25% CONTRACTION",
            "ABOVE 25% CONTRACTION"
        ],
        include_lowest=True
    )

    # Progressive tightening categories.
    df["Tightening Category"] = pd.cut(
        df["Progressive Tightening %"],
        bins=[
            -float("inf"),
            0,
            10,
            25,
            float("inf")
        ],
        labels=[
            "NO TIGHTENING",
            "0-10% TIGHTENING",
            "10-25% TIGHTENING",
            "ABOVE 25% TIGHTENING"
        ],
        include_lowest=True
    )

    results = []

    factors = [
        ("BASE WIDTH", "Width Category"),
        ("VOLUME", "Volume Category"),
        ("PROGRESSIVE TIGHTENING", "Tightening Category")
    ]

    for factor_name, column in factors:

        grouped = df.groupby(
            [
                "Base Duration Weeks",
                column,
                "Stop Model",
                "Holding Sessions"
            ],
            observed=True
        )

        for (
            base_length,
            category,
            model,
            horizon
        ), group in grouped:

            returns = group["Net Return %"]

            winners = returns[returns > 0]
            losers = returns[returns <= 0]

            gross_profit = winners.sum()
            gross_loss = abs(losers.sum())

            profit_factor = (
                gross_profit / gross_loss
                if gross_loss > 0
                else None
            )

            results.append({

                "Base Duration Weeks": base_length,

                "Quality Factor": factor_name,

                "Quality Category": str(category),

                "Stop Model": model,

                "Holding Sessions": horizon,

                "Total Trades": len(group),

                "Win Rate %": round(
                    len(winners) / len(group) * 100,
                    2
                ),

                "Average Return %": round(
                    returns.mean(), 2
                ),

                "Profit Factor": (
                    round(profit_factor, 2)
                    if profit_factor is not None
                    else None
                )

            })

    return pd.DataFrame(results)


    

