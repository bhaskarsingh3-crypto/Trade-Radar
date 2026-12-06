
import pandas as pd


# ==========================================
# FLAT BASE RANKING ENGINE V2
# Selective BUY / STRONG WATCH system
# Independent of main Trade Radar
# ==========================================

MAX_BUY_PER_CATEGORY = 5
MAX_WATCH_PER_CATEGORY = 10

MIN_BUY_SCORE = 75
MIN_WATCH_SCORE = 70

MIN_BREAKOUT_VOLUME = 1.5
MAX_BASE_WIDTH = 35
MIN_VOLUME_CONTRACTION = 10
MAX_VOLUME_CONTRACTION = 40
MAX_PIVOT_DISTANCE = 3
MIN_REWARD_RISK = 2.0


def _number(value):
    try:
        result = pd.to_numeric(value, errors="coerce")
        return float(result) if pd.notna(result) else None
    except (TypeError, ValueError):
        return None


def _is_true(value):
    if isinstance(value, bool):
        return value

    return str(value).strip().upper() in ("TRUE", "1", "YES")


def score_base_width(value):
    value = _number(value)

    if value is None:
        return 0
    if value <= 25:
        return 25
    if value <= 30:
        return 22
    if value <= 35:
        return 18
    if value <= 45:
        return 12
    if value <= 60:
        return 5

    return 0


def score_volume_contraction(value):
    value = _number(value)

    if value is None or value < 0:
        return 0
    if 10 <= value <= 25:
        return 20
    if 25 < value <= 40:
        return 16
    if 5 <= value < 10:
        return 14
    if 40 < value <= 50:
        return 10
    if 0 <= value < 5:
        return 8

    return 5


def score_progressive_tightening(value):
    value = _number(value)

    if value is None or value < 0:
        return 0
    if value >= 20:
        return 15
    if value >= 10:
        return 12

    return 8


def score_base_position(value):
    value = _number(value)

    if value is None:
        return 0
    if value >= 90:
        return 15
    if value >= 80:
        return 12
    if value >= 70:
        return 8

    return 0


def score_weekly_trend(value):
    return 15 if _is_true(value) else 0


def score_daily_ema20(close, ema20):
    close = _number(close)
    ema20 = _number(ema20)

    if close is None or ema20 is None or ema20 <= 0:
        return 0
    if close >= ema20:
        return 10
    if close >= ema20 * 0.99:
        return 5

    return 0


def add_flat_base_scores(results):
    if results is None or results.empty:
        return pd.DataFrame()

    df = results.copy()

    required = [
        "Base Width %",
        "Volume Contraction %",
        "Progressive Tightening %",
        "Base Position %",
        "Weekly Trend Confirmed",
        "Daily Close",
        "Daily EMA20",
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            "Ranking cannot run. Missing columns: "
            + ", ".join(missing)
        )

    df["Width Score"] = df["Base Width %"].apply(
        score_base_width
    )

    df["Volume Score"] = df["Volume Contraction %"].apply(
        score_volume_contraction
    )

    df["Tightening Score"] = df[
        "Progressive Tightening %"
    ].apply(score_progressive_tightening)

    df["Position Score"] = df["Base Position %"].apply(
        score_base_position
    )

    df["Weekly Trend Score"] = df[
        "Weekly Trend Confirmed"
    ].apply(score_weekly_trend)

    df["EMA20 Score"] = df.apply(
        lambda row: score_daily_ema20(
            row["Daily Close"],
            row["Daily EMA20"]
        ),
        axis=1
    )

    score_columns = [
        "Width Score",
        "Volume Score",
        "Tightening Score",
        "Position Score",
        "Weekly Trend Score",
        "EMA20 Score",
    ]

    df["Setup Score"] = df[score_columns].sum(axis=1)

    df["Setup Grade"] = df["Setup Score"].apply(
        lambda x: (
            "Strong" if x >= 80 else
            "Good" if x >= 65 else
            "Average" if x >= 50 else
            "Weak"
        )
    )

    return df


def get_reward_risk(row):
    """
    Read an explicitly calculated reward/risk ratio.
    No ratio is invented when the source data lacks it.
    """

    possible_columns = [
        "Reward Risk Ratio",
        "Risk Reward Ratio",
        "Risk/Reward Ratio",
        "Reward/Risk Ratio",
        "RR Ratio",
    ]

    for column in possible_columns:
        if column in row.index:
            return _number(row[column])

    return None


def classify_setup(row):
    """
    Assign BUY or STRONG WATCH.
    All other setups remain hidden.
    """

    score = _number(row.get("Setup Score"))
    width = _number(row.get("Base Width %"))
    contraction = _number(row.get("Volume Contraction %"))
    tightening = _number(row.get("Progressive Tightening %"))
    position = _number(row.get("Base Position %"))
    close = _number(row.get("Daily Close"))
    ema20 = _number(row.get("Daily EMA20"))
    base_high = _number(row.get("Base High"))
    volume_ratio = _number(row.get("Daily Volume Ratio"))

    weekly = _is_true(row.get("Weekly Trend Confirmed"))
    status = str(row.get("Breakout Status", "")).strip().upper()

    if (
        score is None
        or width is None
        or contraction is None
        or tightening is None
        or close is None
        or ema20 is None
        or base_high is None
        or base_high <= 0
    ):
        return "HIDDEN", "Required setup data unavailable"

    if not weekly:
        return "HIDDEN", "Weekly trend not confirmed"

    if width > MAX_BASE_WIDTH:
        return "HIDDEN", "Base is too wide"

    if contraction < MIN_VOLUME_CONTRACTION:
        return "HIDDEN", "Insufficient volume contraction"

    if contraction > MAX_VOLUME_CONTRACTION:
        return "HIDDEN", "Volume contraction outside preferred range"

    if tightening < 0:
        return "HIDDEN", "Progressive tightening is negative"

    if close < ema20:
        return "HIDDEN", "Price below daily EMA20"

    if position is None or position < 80:
        return "HIDDEN", "Price position inside base is weak"

    if score < MIN_WATCH_SCORE:
        return "HIDDEN", "Setup quality score below threshold"

    pivot_distance = (
        (base_high - close) / base_high
    ) * 100

    # BUY requires every breakout and risk condition.
    if status == "BREAKOUT CONFIRMED":

        rr = get_reward_risk(row)

        if close <= base_high:
            return "HIDDEN", "Confirmed breakout price not validated"

        if volume_ratio is None or volume_ratio < MIN_BREAKOUT_VOLUME:
            return "STRONG WATCH", "Breakout needs stronger volume"

        if score < MIN_BUY_SCORE:
            return "STRONG WATCH", "Breakout quality score below BUY threshold"

        if rr is None:
            return "STRONG WATCH", "Verified reward/risk data unavailable"

        if rr < MIN_REWARD_RISK:
            return "HIDDEN", "Reward/risk below 2:1"

        return "BUY", "Confirmed breakout, strong volume and reward/risk passed"

    # A stock just above pivot without volume confirmation
    # can remain on the watchlist.
    if status in (
        "BREAKOUT - LOW VOLUME",
        "BREAKOUT - VOLUME UNAVAILABLE"
    ):
        if pivot_distance >= -MAX_PIVOT_DISTANCE:
            return "STRONG WATCH", "Breakout awaiting volume confirmation"

        return "HIDDEN", "Price too extended above pivot"

    # BASE FORMING: must be close to the pivot.
    if status == "BASE FORMING":

        if 0 <= pivot_distance <= MAX_PIVOT_DISTANCE:
            return "STRONG WATCH", "Quality base approaching breakout"

        return "HIDDEN", "Not close enough to breakout pivot"

    return "HIDDEN", "Breakout status not eligible"


def build_ranked_watchlists(results):
    """
    Return:
    1. Scored observations
    2. Selective Swing BUY / STRONG WATCH list
    3. Selective Positional BUY / STRONG WATCH list

    Maximum 5 BUY and 10 STRONG WATCH per category.
    """

    scored = add_flat_base_scores(results)

    if scored.empty:
        return scored, scored, scored

    required = ["Base Duration Weeks", "Symbol"]

    missing = [
        column for column in required
        if column not in scored.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    scored["Base Duration Weeks"] = pd.to_numeric(
        scored["Base Duration Weeks"],
        errors="coerce"
    )

    classifications = scored.apply(
        classify_setup,
        axis=1
    )

    scored["Action"] = classifications.apply(
        lambda x: x[0]
    )

    scored["Action Reason"] = classifications.apply(
        lambda x: x[1]
    )

    sort_columns = [
        "Setup Score",
        "Base Width %",
        "Volume Contraction %",
        "Progressive Tightening %",
    ]

    ascending = [False, True, False, False]

    if "Daily Volume Ratio" in scored.columns:
        sort_columns.append("Daily Volume Ratio")
        ascending.append(False)

    if "Signal Date" in scored.columns:
        sort_columns.append("Signal Date")
        ascending.append(False)

    scored = scored.sort_values(
        sort_columns,
        ascending=ascending,
        na_position="last"
    ).reset_index(drop=True)

    def make_category(frame, minimum, maximum):
        category = frame[
            frame["Base Duration Weeks"].between(
                minimum, maximum
            )
            & frame["Action"].isin(["BUY", "STRONG WATCH"])
        ].copy()

        category = category.drop_duplicates(
            subset=["Symbol"],
            keep="first"
        )

        buys = category[
            category["Action"] == "BUY"
        ].head(MAX_BUY_PER_CATEGORY)

        watches = category[
            category["Action"] == "STRONG WATCH"
        ].head(MAX_WATCH_PER_CATEGORY)

        selected = pd.concat(
            [buys, watches],
            ignore_index=True
        )

        selected["_Action Order"] = selected["Action"].map({
            "BUY": 0,
            "STRONG WATCH": 1
        })

        selected = selected.sort_values(
            ["_Action Order", "Setup Score"],
            ascending=[True, False]
        ).drop(columns=["_Action Order"])

        selected = selected.reset_index(drop=True)

        selected.insert(
            0,
            "Rank",
            range(1, len(selected) + 1)
        )

        return selected

    swing = make_category(scored, 20, 40)
    positional = make_category(scored, 40, 100)

    return scored, swing, positional
