

import pandas as pd
import numpy as np


# ==========================================================
# BREAKOUT RESEARCH ENGINE V1
# Independent historical breakout testing
# No order placement
# ==========================================================

BREAKOUT_LOOKBACKS = [20, 40, 55]

VOLUME_THRESHOLDS = [1.5, 2.0, 2.5]

TREND_FILTERS = ["EMA20", "EMA50"]

HOLDING_HORIZONS = [
    5, 10, 20, 40, 60, 120, 250, 500, 750
]

FIXED_TARGETS_R = [1.0, 2.0, 3.0]

TRAILING_METHODS = [
    "ATR_TRAIL",
    "EMA20_TRAIL",
    "EMA50_TRAIL"
]

INITIAL_STOP_ATR = 1.5

TRAILING_ATR_MULTIPLIER = 2.0

ATR_PERIOD = 14

VOLUME_AVERAGE_PERIOD = 20

# Approximate round-trip costs: brokerage, taxes,
# charges and slippage combined. Adjust after validation.
ROUND_TRIP_COST_PCT = 0.001


# ==========================================================
# PREPARE HISTORICAL DATA
# ==========================================================

def prepare_data(df):

    required = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    data = df[required].copy()

    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce"
    )

    for col in [
        "Open", "High", "Low", "Close", "Volume"
    ]:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = (
        data.dropna()
        .sort_values("Date")
        .drop_duplicates("Date", keep="last")
        .reset_index(drop=True)
    )

    data = data[
        (data["Open"] > 0)
        & (data["High"] > 0)
        & (data["Low"] > 0)
        & (data["Close"] > 0)
        & (data["Volume"] >= 0)
        & (
            data["High"]
            >= data[["Open", "Close", "Low"]].max(axis=1)
        )
        & (
            data["Low"]
            <= data[["Open", "Close", "High"]].min(axis=1)
        )
    ].copy()

    data = data.reset_index(drop=True)

    if len(data) < 300:
        raise ValueError(
            f"Insufficient history: {len(data)} candles"
        )

    # ------------------------------------------
    # EMA
    # ------------------------------------------

    data["EMA20"] = data["Close"].ewm(
        span=20,
        adjust=False
    ).mean()

    data["EMA50"] = data["Close"].ewm(
        span=50,
        adjust=False
    ).mean()

    # ------------------------------------------
    # ATR 14 - Wilder smoothing
    # ------------------------------------------

    previous_close = data["Close"].shift(1)

    true_range = pd.concat(
        [
            data["High"] - data["Low"],
            (data["High"] - previous_close).abs(),
            (data["Low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    data["ATR14"] = true_range.ewm(
        alpha=1 / ATR_PERIOD,
        adjust=False
    ).mean()

    # ------------------------------------------
    # PRIOR 20-DAY VOLUME AVERAGE
    # Excludes current breakout candle
    # ------------------------------------------

    data["VolumeAvg20"] = (
        data["Volume"]
        .shift(1)
        .rolling(VOLUME_AVERAGE_PERIOD)
        .mean()
    )

    data["VolumeRatio"] = (
        data["Volume"]
        / data["VolumeAvg20"].replace(0, np.nan)
    )

    # ------------------------------------------
    # PRIOR HIGH FOR EACH BREAKOUT LOOKBACK
    # Excludes current candle
    # ------------------------------------------

    for lookback in BREAKOUT_LOOKBACKS:

        data[f"PriorHigh_{lookback}"] = (
            data["High"]
            .shift(1)
            .rolling(lookback)
            .max()
        )

    return data.reset_index(drop=True)


# ==========================================================
# BUILD BREAKOUT SIGNAL
# ==========================================================

def get_breakout_signal(
    data,
    index,
    lookback,
    volume_threshold,
    trend_filter
):

    row = data.iloc[index]

    prior_high = row[f"PriorHigh_{lookback}"]

    if pd.isna(prior_high):
        return False

    if pd.isna(row["VolumeRatio"]):
        return False

    if pd.isna(row["ATR14"]) or row["ATR14"] <= 0:
        return False

    if row["Close"] <= prior_high:
        return False

    if row["VolumeRatio"] < volume_threshold:
        return False

    if trend_filter == "EMA20":

        if row["Close"] <= row["EMA20"]:
            return False

    elif trend_filter == "EMA50":

        if row["Close"] <= row["EMA50"]:
            return False

    return True


# ==========================================================
# SIMULATE ONE TRADE
# ==========================================================

def simulate_trade(
    data,
    symbol,
    signal_index,
    lookback,
    volume_threshold,
    trend_filter,
    exit_method,
    horizon,
    target_r=None
):

    entry_index = signal_index + 1

    if entry_index >= len(data):
        return None

    signal_row = data.iloc[signal_index]
    entry_row = data.iloc[entry_index]

    entry_price = float(entry_row["Open"])

    signal_atr = float(signal_row["ATR14"])

    initial_stop = (
        entry_price
        - INITIAL_STOP_ATR * signal_atr
    )

    initial_risk = entry_price - initial_stop

    if (
        entry_price <= 0
        or initial_risk <= 0
        or initial_stop <= 0
    ):
        return None

    target_price = None

    if target_r is not None:

        target_price = (
            entry_price
            + target_r * initial_risk
        )

    last_index = min(
        entry_index + horizon - 1,
        len(data) - 1
    )

    exit_price = None
    exit_reason = None
    exit_index = last_index

    current_stop = initial_stop

    highest_close = entry_price

    highest_high = entry_price
    lowest_low = entry_price

    # ------------------------------------------
    # WALK FORWARD THROUGH FUTURE CANDLES
    # ------------------------------------------

    for j in range(entry_index, last_index + 1):

        row = data.iloc[j]

        open_price = float(row["Open"])
        high_price = float(row["High"])
        low_price = float(row["Low"])
        close_price = float(row["Close"])

        highest_high = max(
            highest_high,
            high_price
        )

        lowest_low = min(
            lowest_low,
            low_price
        )

        # --------------------------------------
        # INITIAL / ACTIVE STOP
        # --------------------------------------

        if open_price <= current_stop:

            exit_price = open_price
            exit_reason = "STOP_GAP"
            exit_index = j
            break

        if low_price <= current_stop:

            exit_price = current_stop
            exit_reason = "STOP"
            exit_index = j
            break

        # --------------------------------------
        # FIXED R TARGET
        # Conservative assumption:
        # stop is checked before target.
        # --------------------------------------

        if target_price is not None:

            if open_price >= target_price:

                exit_price = open_price
                exit_reason = "TARGET_GAP"
                exit_index = j
                break

            if high_price >= target_price:

                exit_price = target_price
                exit_reason = "TARGET"
                exit_index = j
                break

        # --------------------------------------
        # TRAILING EXIT
        # Updated only after today's candle closes.
        # New stop applies from next session.
        # --------------------------------------

        if exit_method == "ATR_TRAIL":

            atr = row["ATR14"]

            if pd.notna(atr) and atr > 0:

                candidate_stop = (
                    max(highest_close, close_price)
                    - TRAILING_ATR_MULTIPLIER * float(atr)
                )

                current_stop = max(
                    current_stop,
                    candidate_stop
                )

        elif exit_method == "EMA20_TRAIL":

            if close_price < row["EMA20"]:

                exit_price = close_price
                exit_reason = "EMA20_EXIT"
                exit_index = j
                break

        elif exit_method == "EMA50_TRAIL":

            if close_price < row["EMA50"]:

                exit_price = close_price
                exit_reason = "EMA50_EXIT"
                exit_index = j
                break

        highest_close = max(
            highest_close,
            close_price
        )

    # ------------------------------------------
    # HORIZON EXIT
    # ------------------------------------------

    if exit_price is None:

        exit_price = float(
            data.iloc[exit_index]["Close"]
        )

        exit_reason = "HORIZON_EXIT"

    gross_return_pct = (
        (exit_price / entry_price) - 1
    ) * 100

    net_return_pct = (
        gross_return_pct
        - ROUND_TRIP_COST_PCT * 100
    )

    gross_r = (
        (exit_price - entry_price)
        / initial_risk
    )

    cost_r = (
        entry_price
        * ROUND_TRIP_COST_PCT
        / initial_risk
    )

    net_r = gross_r - cost_r

    mfe_r = (
        (highest_high - entry_price)
        / initial_risk
    )

    mae_r = (
        (lowest_low - entry_price)
        / initial_risk
    )

    return {
        "Symbol": symbol,
        "Signal Date": signal_row["Date"],
        "Entry Date": entry_row["Date"],
        "Exit Date": data.iloc[exit_index]["Date"],

        "Lookback": lookback,
        "Volume Threshold": volume_threshold,
        "Trend Filter": trend_filter,

        "Exit Method": exit_method,
        "Target R": target_r,
        "Holding Horizon": horizon,

        "Entry": round(entry_price, 2),
        "Initial Stop": round(initial_stop, 2),
        "Exit": round(exit_price, 2),

        "Exit Reason": exit_reason,
        "Holding Sessions": (
            exit_index - entry_index + 1
        ),

        "Volume Ratio": round(
            float(signal_row["VolumeRatio"]), 2
        ),

        "Gross Return %": round(
            gross_return_pct, 3
        ),

        "Net Return %": round(
            net_return_pct, 3
        ),

        "Gross R": round(gross_r, 3),
        "Net R": round(net_r, 3),

        "MFE R": round(mfe_r, 3),
        "MAE R": round(mae_r, 3)
    }


# ==========================================================
# BACKTEST ONE STOCK
# ==========================================================

def backtest_symbol(symbol, raw_data):

    data = prepare_data(raw_data)

    all_trades = []

    for lookback in BREAKOUT_LOOKBACKS:

        for volume_threshold in VOLUME_THRESHOLDS:

            for trend_filter in TREND_FILTERS:

                signals = []

                for i in range(len(data) - 1):

                    if get_breakout_signal(
                        data,
                        i,
                        lookback,
                        volume_threshold,
                        trend_filter
                    ):
                        signals.append(i)

                if not signals:
                    continue

                exit_configurations = []

                for target in FIXED_TARGETS_R:

                    exit_configurations.append(
                        ("FIXED_TARGET", target)
                    )

                for method in TRAILING_METHODS:

                    exit_configurations.append(
                        (method, None)
                    )

                for exit_method, target_r in exit_configurations:

                    for horizon in HOLDING_HORIZONS:

                        next_available_signal = 0

                        for signal_index in signals:

                            if (
                                signal_index
                                < next_available_signal
                            ):
                                continue

                            trade = simulate_trade(
                                data=data,
                                symbol=symbol,
                                signal_index=signal_index,
                                lookback=lookback,
                                volume_threshold=volume_threshold,
                                trend_filter=trend_filter,
                                exit_method=exit_method,
                                horizon=horizon,
                                target_r=target_r
                            )

                            if trade is None:
                                continue

                            all_trades.append(trade)

                            # No overlapping trades for the
                            # same stock/configuration.
                            exit_date = trade["Exit Date"]

                            matching = data.index[
                                data["Date"] == exit_date
                            ]

                            if len(matching):

                                next_available_signal = (
                                    int(matching[0]) + 1
                                )

    return all_trades


# ==========================================================
# SUMMARIZE RESULTS
# ==========================================================

def summarize_results(trades_df):

    if trades_df.empty:
        return pd.DataFrame()

    group_columns = [
        "Lookback",
        "Volume Threshold",
        "Trend Filter",
        "Exit Method",
        "Target R",
        "Holding Horizon"
    ]

    results = []

    for keys, group in trades_df.groupby(
        group_columns,
        dropna=False
    ):

        net_r = group["Net R"]

        winners = group[
            group["Net R"] > 0
        ]

        losers = group[
            group["Net R"] < 0
        ]

        gross_profit = winners["Net R"].sum()

        gross_loss = abs(
            losers["Net R"].sum()
        )

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else np.nan
        )

        results.append({

            **dict(zip(group_columns, keys)),

            "Trades": len(group),

            "Win Rate %": round(
                (group["Net R"] > 0).mean() * 100,
                2
            ),

            "Average Net R": round(
                net_r.mean(), 3
            ),

            "Median Net R": round(
                net_r.median(), 3
            ),

            "Profit Factor": round(
                profit_factor, 3
            ) if pd.notna(profit_factor) else np.nan,

            "Average Net Return %": round(
                group["Net Return %"].mean(), 3
            ),

            "Average MFE R": round(
                group["MFE R"].mean(), 3
            ),

            "Average MAE R": round(
                group["MAE R"].mean(), 3
            ),

            "Reached 2R MFE %": round(
                (group["MFE R"] >= 2).mean() * 100,
                2
            ),

            "Reached 3R MFE %": round(
                (group["MFE R"] >= 3).mean() * 100,
                2
            ),

            "Reached 5R MFE %": round(
                (group["MFE R"] >= 5).mean() * 100,
                2
            ),

            "Average Holding Sessions": round(
                group["Holding Sessions"].mean(), 1
            )
        })

    return (
        pd.DataFrame(results)
        .sort_values(
            ["Average Net R", "Profit Factor"],
            ascending=False,
            na_position="last"
        )
        .reset_index(drop=True)
    )
