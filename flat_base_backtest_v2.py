
import pandas as pd
import numpy as np

from flat_base_quality_engine import (
    detect_flat_base_quality,
    MIN_DAILY_HISTORY,
    MIN_WEEKLY_HISTORY,
    BASE_LENGTHS_WEEKS,
    prepare_quality_daily_data,
    prepare_quality_weekly_data,
    calculate_base_quality_metrics,
    get_duration_category
)

from flat_base_ranking import build_ranked_watchlists


# ==========================================
# FLAT BASE BACKTEST V2.5
# Gap-aware cached backtest
# Strategy rules unchanged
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

    df = (
        df.sort_values("Date")
        .drop_duplicates("Date", keep="last")
        .reset_index(drop=True)
    )

    if "_segment_id" not in df.columns:
        df["_segment_id"] = 0

    return df


# ==========================================
# SEGMENT HELPERS
# ==========================================

def get_segment_start_index(daily, daily_index):

    segment_id = daily.iloc[daily_index]["_segment_id"]

    segment_indices = daily.index[
        daily["_segment_id"] == segment_id
    ]

    if len(segment_indices) == 0:
        return None

    return int(segment_indices[0])


def get_segment_daily(daily, daily_index):

    segment_id = daily.iloc[daily_index]["_segment_id"]

    segment_start = get_segment_start_index(
        daily, daily_index
    )

    if segment_start is None:
        return None

    return (
        daily.iloc[segment_start:daily_index + 1]
        .copy()
        .reset_index(drop=True)
    )


# ==========================================
# CACHED SIGNAL GENERATION
# Same original V3 conditions
# Uses only the current continuous segment
# ==========================================

def get_cached_daily_signal(
    symbol,
    daily,
    weekly,
    weekly_dates,
    daily_index
):

    if daily_index < 0 or daily_index >= len(daily):
        return pd.DataFrame()

    segment_id = daily.iloc[daily_index]["_segment_id"]

    segment_start = get_segment_start_index(
        daily, daily_index
    )

    if segment_start is None:
        return pd.DataFrame()

    continuous_daily_count = daily_index - segment_start + 1

    if continuous_daily_count < MIN_DAILY_HISTORY:
        return pd.DataFrame()

    latest_daily = daily.iloc[daily_index]

    signal_date = pd.Timestamp(latest_daily["Date"])

    signal_week_end = (
        signal_date
        + pd.Timedelta(
            days=(4 - signal_date.weekday()) % 7
        )
    ).normalize()

    # Only weekly candles from this continuous segment.

    weekly_segment = weekly[
        weekly["_segment_id"] == segment_id
    ].copy()

    if weekly_segment.empty:
        return pd.DataFrame()

    weekly_segment = (
        weekly_segment.sort_values("Date")
        .reset_index(drop=True)
    )

    weekly_dates_segment = weekly_segment["Date"].to_numpy(
        dtype="datetime64[ns]"
    )

    # Friday includes the completed current week.
    # Monday-Thursday excludes the incomplete week.

    if signal_date.weekday() == 4:

        weekly_end = np.searchsorted(
            weekly_dates_segment,
            np.datetime64(signal_week_end),
            side="right"
        )

    else:

        weekly_end = np.searchsorted(
            weekly_dates_segment,
            np.datetime64(signal_week_end),
            side="left"
        )

    if weekly_end < MIN_WEEKLY_HISTORY:
        return pd.DataFrame()

    latest_weekly = weekly_segment.iloc[weekly_end - 1]

    weekly_trend_ok = (
        latest_weekly["Close"] > latest_weekly["EMA20"]
        and latest_weekly["EMA20"] > latest_weekly["EMA50"]
    )

    if not weekly_trend_ok:
        return pd.DataFrame()

    # Exclude the signal week from the base.

    base_end = np.searchsorted(
        weekly_dates_segment,
        np.datetime64(signal_week_end),
        side="left"
    )

    if base_end <= 0:
        return pd.DataFrame()

    base_history = weekly_segment.iloc[:base_end]

    daily_close = float(latest_daily["Close"])

    # Previous 20 completed daily candles.
    # Never use volume from an earlier segment.

    previous_daily = daily.iloc[
        max(segment_start, daily_index - 20):daily_index
    ]

    average_volume = previous_daily["Volume"].mean()

    current_volume = float(latest_daily["Volume"])

    if pd.isna(average_volume) or average_volume <= 0:
        volume_ratio = None
    else:
        volume_ratio = round(
            current_volume / average_volume, 3
        )

    results = []

    for length in BASE_LENGTHS_WEEKS:

        if len(base_history) < length:
            continue

        base = base_history.iloc[-length:]

        metrics = calculate_base_quality_metrics(base)

        if metrics is None:
            continue

        base_high = metrics["Base High"]
        base_low = metrics["Base Low"]

        base_range = base_high - base_low

        if not np.isfinite(base_range) or base_range <= 0:
            continue

        base_position = (
            (
                float(latest_weekly["Close"]) - base_low
            )
            / base_range
            * 100
        )

        if base_position < 70:
            continue

        breakout = daily_close > base_high

        if breakout and volume_ratio is not None:

            if volume_ratio >= 1.5:
                breakout_status = "BREAKOUT CONFIRMED"
            else:
                breakout_status = "BREAKOUT - LOW VOLUME"

        elif breakout:

            breakout_status = "BREAKOUT - VOLUME UNAVAILABLE"

        else:

            breakout_status = "BASE FORMING"

        result = {

            "Signal Date": signal_date,

            "Pattern": "FLAT BASE",

            "Base Duration Weeks": length,

            "Base Duration Category": (
                get_duration_category(length)
            ),

            "Weekly Trend Confirmed": True,

            "Weekly Close": round(
                float(latest_weekly["Close"]), 2
            ),

            "Base Position %": round(
                float(base_position), 2
            ),

            "Daily Close": round(
                daily_close, 2
            ),

            "Daily Volume Ratio": volume_ratio,

            "Breakout": breakout,

            "Breakout Status": breakout_status,

            "Daily EMA20": round(
                float(latest_daily["EMA20"]), 2
            ),

            "Daily ATR14": (
                round(float(latest_daily["ATR14"]), 2)
                if pd.notna(latest_daily["ATR14"])
                else None
            ),

            "Base Start Date": base["Date"].iloc[0],

            "Base End Date": base["Date"].iloc[-1],

            "Base Weeks Used": len(base),

            "Signal Week Excluded": True
        }

        result.update(metrics)
        result["Symbol"] = symbol

        results.append(result)

    return pd.DataFrame(results)


# ==========================================
# SIGNAL EQUIVALENCE VALIDATION
# Original quality engine vs cached engine
# ==========================================

def validate_cached_signal_engine(
    prepared,
    weekly_cache,
    weekly_date_cache
):

    print(
        "\nValidating cached engine against quality engine..."
    )

    symbols = list(prepared.keys())[:3]

    compare_columns = [
        "Signal Date",
        "Base Duration Weeks",
        "Breakout Status",
        "Daily Volume Ratio",
        "Daily Close",
        "Daily EMA20",
        "Daily ATR14",
        "Weekly Close",
        "Base Position %",
        "Base High",
        "Base Low",
        "Base Width %",
        "Volume Contraction %",
        "Progressive Tightening %"
    ]

    checks = 0

    for symbol in symbols:

        daily = prepared[symbol]

        segment_ids = daily["_segment_id"].drop_duplicates().tolist()

        test_indices = set()

        # Test the first eligible date, middle and last
        # date of each continuous segment.

        for segment_id in segment_ids:

            segment_indices = daily.index[
                daily["_segment_id"] == segment_id
            ].tolist()

            if len(segment_indices) < MIN_DAILY_HISTORY:
                continue

            first_eligible = (
                segment_indices[MIN_DAILY_HISTORY - 1]
            )

            middle = segment_indices[len(segment_indices) // 2]

            last = segment_indices[-1]

            test_indices.update([
                first_eligible,
                middle,
                last
            ])

        for index in sorted(test_indices):

            historical = daily.iloc[:index + 1].copy()

            original = detect_flat_base_quality(
                historical
            )

            cached = get_cached_daily_signal(
                symbol=symbol,
                daily=daily,
                weekly=weekly_cache[symbol],
                weekly_dates=weekly_date_cache[symbol],
                daily_index=index
            )

            if original.empty and cached.empty:
                checks += 1
                continue

            if original.empty != cached.empty:

                raise RuntimeError(
                    f"Signal mismatch: {symbol}, "
                    f"{historical.iloc[-1]['Date']}, "
                    f"original={len(original)}, "
                    f"cached={len(cached)}"
                )

            original = (
                original.sort_values("Base Duration Weeks")
                .reset_index(drop=True)
            )

            cached = (
                cached.sort_values("Base Duration Weeks")
                .reset_index(drop=True)
            )

            if len(original) != len(cached):

                raise RuntimeError(
                    f"Signal count mismatch: {symbol}, "
                    f"{historical.iloc[-1]['Date']}, "
                    f"original={len(original)}, "
                    f"cached={len(cached)}"
                )

            pd.testing.assert_frame_equal(
                original[compare_columns],
                cached[compare_columns],
                check_dtype=False,
                check_exact=False,
                rtol=1e-8,
                atol=1e-8
            )

            checks += 1

    print(
        f"PASS: {checks} signal-equivalence checks completed."
    )

    return True


# ==========================================
# ACTUAL ENTRY REWARD/RISK
# ==========================================

def validate_actual_entry(row, entry_price):

    stop = pd.to_numeric(
        row.get("Stop Loss"), errors="coerce"
    )

    target = pd.to_numeric(
        row.get("T1 Target"), errors="coerce"
    )

    if pd.isna(stop) or pd.isna(target):
        return None

    if entry_price <= stop or target <= entry_price:
        return None

    risk = entry_price - stop
    reward = target - entry_price

    if risk <= 0:
        return None

    return reward / risk


# ==========================================
# TRADE SIMULATION
# Never crosses a data segment boundary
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

    signal_segment = stock_df.iloc[
        signal_index
    ]["_segment_id"]

    entry_row = stock_df.iloc[entry_index]

    # Do not enter on the first candle after a gap
    # or in a different continuous segment.

    if entry_row["_segment_id"] != signal_segment:
        return None

    if bool(entry_row.get("_data_gap_before", False)):
        return None

    entry_price = float(entry_row["Open"])

    if not np.isfinite(entry_price) or entry_price <= 0:
        return None

    stop = float(signal["Stop Loss"])
    target = float(signal["T1 Target"])
    target2 = float(signal["T2 Target"])

    actual_rr = validate_actual_entry(
        signal, entry_price
    )

    if actual_rr is None or actual_rr < MIN_ACTUAL_REWARD_RISK:
        return None

    exit_index = min(
        entry_index + horizon - 1,
        len(stock_df) - 1
    )

    # If the requested holding period would cross
    # a data boundary, exclude the trade.
    # Do not manufacture an exit price at the boundary.

    for i in range(entry_index, exit_index + 1):

        candle = stock_df.iloc[i]

        if candle["_segment_id"] != signal_segment:
            return None

        if i > entry_index and bool(
            candle.get("_data_gap_before", False)
        ):
            return None

    exit_price = None
    exit_reason = None
    actual_exit_index = None

    for i in range(entry_index, exit_index + 1):

        candle = stock_df.iloc[i]

        day_open = float(candle["Open"])
        day_low = float(candle["Low"])

        if (
            not np.isfinite(day_open)
            or not np.isfinite(day_low)
            or day_open <= 0
            or day_low <= 0
        ):
            return None

        if day_open <= stop:

            exit_price = day_open
            exit_reason = "STOP LOSS - GAP"
            actual_exit_index = i
            break

        if day_low <= stop:

            exit_price = stop
            exit_reason = "STOP LOSS"
            actual_exit_index = i
            break

    if exit_price is None:

        exit_price = float(
            stock_df.iloc[exit_index]["Close"]
        )

        exit_reason = "HOLDING PERIOD COMPLETED"
        actual_exit_index = exit_index

    if not np.isfinite(exit_price) or exit_price <= 0:
        return None

    gross_return_pct = (
        (exit_price - entry_price) / entry_price
    ) * 100

    net_return_pct = (
        gross_return_pct - round_trip_cost_pct
    )

    risk_per_share = entry_price - stop

    gross_r = (
        (exit_price - entry_price) / risk_per_share
    )

    return {

        "Symbol": symbol,
        "Category": category,
        "Signal Date": signal["Signal Date"],
        "Entry Date": entry_row["Date"],
        "Exit Date": stock_df.iloc[actual_exit_index]["Date"],
        "Base Duration Weeks": signal["Base Duration Weeks"],
        "Setup Score": signal["Setup Score"],
        "Breakout Status": signal["Breakout Status"],
        "Signal Close": signal["Daily Close"],
        "Entry Price": round(entry_price, 2),
        "Stop Loss": round(stop, 2),
        "T1 Target": round(target, 2),
        "T2 Target": round(target2, 2),
        "Actual Entry Reward Risk": round(actual_rr, 2),
        "Holding Horizon": horizon,
        "Exit Price": round(exit_price, 2),
        "Exit Reason": exit_reason,
        "Gross Return %": round(gross_return_pct, 3),
        "Transaction Cost %": round(round_trip_cost_pct, 3),
        "Net Return %": round(net_return_pct, 3),
        "Gross R Multiple": round(gross_r, 3)
    }


# ==========================================
# PERFORMANCE REPORT
# ==========================================

def performance_report(trades):

    if trades is None or trades.empty:
        return pd.DataFrame()

    rows = []

    for (category, horizon), group in trades.groupby(
        ["Category", "Holding Horizon"],
        dropna=False
    ):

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

        equity = (1 + returns / 100).cumprod()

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

            "Average Win %": (
                round(wins.mean(), 3)
                if len(wins) else 0
            ),

            "Average Loss %": (
                round(losses.mean(), 3)
                if len(losses) else 0
            ),

            "Profit Factor": round(
                profit_factor, 3
            ),

            "Average Gross R": round(
                group["Gross R Multiple"].mean(), 3
            ),

            "Sequential Trade-Curve Drawdown %": round(
                drawdown.min(), 3
            )
        })

    return pd.DataFrame(rows)


# ==========================================
# OPTIMISED HISTORICAL BACKTEST
# ==========================================

def run_v5_historical_backtest(
    stock_data,
    horizons=DEFAULT_HORIZONS,
    round_trip_cost_pct=DEFAULT_ROUND_TRIP_COST_PCT
):

    prepared = {}
    weekly_cache = {}
    weekly_date_cache = {}

    failed_stocks = []

    print("\nPreparing daily and weekly data...")

    for symbol, raw_df in stock_data.items():

        try:

            daily = prepare_stock_data(raw_df)

            if daily is None:

                failed_stocks.append({
                    "Symbol": symbol,
                    "Error": "Insufficient or invalid daily history"
                })

                continue

            weekly = prepare_quality_weekly_data(daily)

            if weekly is None or weekly.empty:

                failed_stocks.append({
                    "Symbol": symbol,
                    "Error": "Insufficient weekly history"
                })

                continue

            if "_segment_id" not in weekly.columns:
                raise RuntimeError(
                    "Weekly data is missing _segment_id. "
                    "Check the V4 quality engine."
                )

            weekly = (
                weekly.sort_values(
                    ["_segment_id", "Date"]
                )
                .reset_index(drop=True)
            )

            prepared[symbol] = daily
            weekly_cache[symbol] = weekly

            weekly_date_cache[symbol] = (
                weekly["Date"].to_numpy(
                    dtype="datetime64[ns]"
                )
            )

            print(
                f"Prepared {symbol}: "
                f"{len(daily)} valid daily candles, "
                f"{len(weekly)} weekly candles, "
                f"{daily['_segment_id'].nunique()} segments"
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

    # Validate cached signals before full simulation.

    validate_cached_signal_engine(
        prepared,
        weekly_cache,
        weekly_date_cache
    )

    # Build date-to-stock index.
    # Start only after enough continuous daily history
    # exists inside each segment.

    events_by_date = {}

    print("\nBuilding historical date index...")

    for symbol, daily in prepared.items():

        for segment_id in daily["_segment_id"].drop_duplicates():

            segment_indices = daily.index[
                daily["_segment_id"] == segment_id
            ].tolist()

            if len(segment_indices) < MIN_DAILY_HISTORY:
                continue

            first_eligible_position = MIN_DAILY_HISTORY - 1

            for index in segment_indices[first_eligible_position:]:

                signal_date = pd.Timestamp(
                    daily.iloc[index]["Date"]
                )

                events_by_date.setdefault(
                    signal_date, []
                ).append((symbol, index))

    all_dates = sorted(events_by_date.keys())

    trades_by_horizon = {
        horizon: [] for horizon in horizons
    }

    last_exit = {
        horizon: {} for horizon in horizons
    }

    print("\nStarting gap-aware historical simulation...")

    for date_number, signal_date in enumerate(
        all_dates, start=1
    ):

        daily_observations = []

        for symbol, daily_index in events_by_date[signal_date]:

            try:

                observations = get_cached_daily_signal(
                    symbol=symbol,
                    daily=prepared[symbol],
                    weekly=weekly_cache[symbol],
                    weekly_dates=weekly_date_cache[symbol],
                    daily_index=daily_index
                )

                if not observations.empty:
                    daily_observations.append(observations)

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

        try:

            scored, swing, positional = build_ranked_watchlists(
                universe_results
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

                previous_exit = last_exit[horizon].get(symbol)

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

                    trades_by_horizon[horizon].append(trade)

                    last_exit[horizon][symbol] = trade["Exit Date"]

                except Exception as error:

                    failed_stocks.append({
                        "Symbol": symbol,
                        "Error": (
                            f"Trade simulation error: {error}"
                        )
                    })

        if date_number % 50 == 0:

            print(
                f"Processed {date_number}/"
                f"{len(all_dates)} market dates"
            )

    all_trades = []

    for horizon in horizons:

        if trades_by_horizon[horizon]:

            all_trades.append(
                pd.DataFrame(trades_by_horizon[horizon])
            )

    if all_trades:

        combined_trades = pd.concat(
            all_trades,
            ignore_index=True
        )

    else:

        combined_trades = pd.DataFrame()

    summary = performance_report(combined_trades)

    print("\nGap-aware simulation completed.")
    print("Prepared stocks:", len(prepared))
    print("Historical market dates:", len(all_dates))
    print("Total trades:", len(combined_trades))

    return (
        combined_trades,
        summary,
        pd.DataFrame(failed_stocks)
    )
