
import pandas as pd
import numpy as np


def calculate_targets(
    daily_df,
    entry,
    stop,
    existing_resistance=None
):
    """
    Dynamic target engine.
    Calculates potential targets only.
    Does not change entry, stop-loss or position sizing.
    """

    result = {
        "T1": None,
        "T1 Source": "UNAVAILABLE",
        "T1 Reward/Risk": None,
        "T2": None,
        "T2 Source": "UNAVAILABLE",
        "T2 Reward/Risk": None,
        "2R Benchmark": None,
        "Target Quality": "AVOID",
        "Target Status": "NO VALID TARGET"
    }

    if daily_df is None or daily_df.empty:
        return result

    try:
        entry = float(entry)
        stop = float(stop)
    except (TypeError, ValueError):
        return result

    if (
        not np.isfinite(entry)
        or not np.isfinite(stop)
        or entry <= 0
        or stop <= 0
        or stop >= entry
    ):
        return result

    risk = entry - stop
    result["2R Benchmark"] = round(entry + 2 * risk, 2)

    required = ["date", "high", "low", "close"]

    if not all(col in daily_df.columns for col in required):
        result["Target Status"] = "MISSING PRICE DATA"
        return result

    df = daily_df.copy()

    try:
        df["date"] = pd.to_datetime(df["date"])

        for col in ["high", "low", "close"]:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

        df = df.dropna(subset=required)
        df = df.sort_values("date").reset_index(drop=True)

    except Exception:
        result["Target Status"] = "INVALID PRICE DATA"
        return result

    if len(df) < 50:
        result["Target Status"] = "INSUFFICIENT HISTORY"
        return result

    candidates = []

    def add_candidate(price, source):
        try:
            price = float(price)

            if (
                np.isfinite(price)
                and price > entry * 1.01
            ):
                candidates.append({
                    "price": round(price, 2),
                    "source": source
                })

        except (TypeError, ValueError):
            pass

    # 1. Resistance already identified by the main scanner.
    if existing_resistance is not None:
        add_candidate(
            existing_resistance,
            "Scanner Pivot Resistance"
        )

    # 2. Confirmed daily swing-high resistance.
    recent = df.tail(180).reset_index(drop=True)

    for i in range(2, len(recent) - 2):
        high = float(recent.iloc[i]["high"])
        nearby = recent["high"].iloc[i - 2:i + 3]

        if high >= float(nearby.max()):
            add_candidate(
                high,
                "Daily Swing Resistance"
            )

    # 3. Highest price in the previous six months.
    # Latest candle is excluded.
    previous = df.iloc[:-1]
    six_month = previous.tail(126)

    if len(six_month) >= 60:
        add_candidate(
            six_month["high"].max(),
            "6-Month High"
        )

    # 4. Fibonacci extensions from a recent validated swing.
    swing_data = df.tail(180).reset_index(drop=True)

    swing_lows = []
    swing_highs = []

    for i in range(2, len(swing_data) - 2):
        low = float(swing_data.iloc[i]["low"])
        high = float(swing_data.iloc[i]["high"])

        nearby_lows = swing_data["low"].iloc[i - 2:i + 3]
        nearby_highs = swing_data["high"].iloc[i - 2:i + 3]

        if low <= float(nearby_lows.min()):
            swing_lows.append((i, low))

        if high >= float(nearby_highs.max()):
            swing_highs.append((i, high))

    valid_swings = []

    latest_close = float(swing_data.iloc[-1]["close"])

    for high_index, high_price in swing_highs:

        # The swing high must be reasonably recent.
        if high_index < 5:
            continue

        if len(swing_data) - 1 - high_index > 90:
            continue

        earlier_lows = [
            item for item in swing_lows
            if 5 <= high_index - item[0] <= 90
        ]

        if not earlier_lows:
            continue

        low_index, low_price = max(
            earlier_lows,
            key=lambda item: item[0]
        )

        swing_range = high_price - low_price

        if swing_range <= 0 or low_price <= 0:
            continue

        # Reject small or weak swings.
        if swing_range / low_price < 0.08:
            continue

        # Price must remain near the swing-high area.
        if latest_close < high_price * 0.95:
            continue

        valid_swings.append((
            high_index,
            low_price,
            high_price,
            swing_range
        ))

    if valid_swings:
        # Use the most recent valid swing.
        valid_swings.sort(
            key=lambda item: item[0],
            reverse=True
        )

        _, swing_low, swing_high, swing_range = (
            valid_swings[0]
        )

        add_candidate(
            swing_low + 1.272 * swing_range,
            "Fibonacci 1.272"
        )

        add_candidate(
            swing_low + 1.618 * swing_range,
            "Fibonacci 1.618"
        )

    # 5. Measured move from a tight consolidation breakout.
    base = df.iloc[:-1].tail(20)

    latest_close = float(df.iloc[-1]["close"])

    if len(base) == 20:
        base_high = float(base["high"].max())
        base_low = float(base["low"].min())

        if base_low > 0:
            consolidation_pct = (
                (base_high - base_low) / base_low
            ) * 100

            if (
                consolidation_pct <= 12
                and latest_close > base_high
            ):
                base_height = base_high - base_low

                add_candidate(
                    base_high + base_height,
                    "Measured Move"
                )

    if not candidates:
        result["Target Status"] = (
            "NO VALID TARGET ABOVE ENTRY"
        )
        return result

    # Source priority is used only when nearby levels
    # are merged. The nearest price cluster remains T1.
    source_priority = {
        "Scanner Pivot Resistance": 1,
        "6-Month High": 2,
        "Daily Swing Resistance": 3,
        "Measured Move": 4,
        "Fibonacci 1.272": 5,
        "Fibonacci 1.618": 6
    }

    candidates.sort(key=lambda item: item["price"])

    # Merge levels that are within 1% of each other.
    clusters = []

    for candidate in candidates:
        if not clusters:
            clusters.append([candidate])
            continue

        cluster_price = min(
            item["price"] for item in clusters[-1]
        )

        distance_pct = (
            abs(candidate["price"] - cluster_price)
            / cluster_price
        ) * 100

        if distance_pct <= 1:
            clusters[-1].append(candidate)
        else:
            clusters.append([candidate])

    # Select the best source to represent each cluster.
    unique_candidates = []

    for cluster in clusters:
        cluster.sort(
            key=lambda item: (
                source_priority.get(item["source"], 99),
                item["price"]
            )
        )

        unique_candidates.append(cluster[0])

    # T1: nearest valid target cluster.
    t1 = unique_candidates[0]

    result["T1"] = t1["price"]
    result["T1 Source"] = t1["source"]

    t1_rr = (t1["price"] - entry) / risk

    result["T1 Reward/Risk"] = round(t1_rr, 2)

    if t1_rr >= 2:
        result["Target Quality"] = "ATTRACTIVE"
        result["Target Status"] = "T1 REWARD/RISK >= 2"

    elif t1_rr >= 1.5:
        result["Target Quality"] = "CONDITIONAL"
        result["Target Status"] = "T1 REWARD/RISK 1.5-2"

    else:
        result["Target Quality"] = "AVOID"
        result["Target Status"] = (
            "T1 REWARD/RISK BELOW 1.5"
        )

    # T2: next distinct target cluster.
    if len(unique_candidates) >= 2:
        t2 = unique_candidates[1]

        result["T2"] = t2["price"]
        result["T2 Source"] = t2["source"]

        t2_rr = (t2["price"] - entry) / risk

        result["T2 Reward/Risk"] = round(t2_rr, 2)

    return result
