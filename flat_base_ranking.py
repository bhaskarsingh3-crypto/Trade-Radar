
import math
import pandas as pd


# ==========================================
# FLAT BASE RANKING ENGINE V5
# Fix target display + BUY validation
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

ATR_STOP_MULTIPLIER = 1.0

SWING_MIN_WEEKS = 20
SWING_MAX_WEEKS = 39

POSITIONAL_MIN_WEEKS = 40
POSITIONAL_MAX_WEEKS = 100


# ==========================================
# HELPERS
# ==========================================

def _number(value):

    try:
        result = pd.to_numeric(value, errors="coerce")

        if pd.isna(result):
            return None

        result = float(result)

        if not math.isfinite(result):
            return None

        return result

    except (TypeError, ValueError):
        return None


def _is_true(value):

    if isinstance(value, bool):
        return value

    return str(value).strip().upper() in (
        "TRUE", "1", "YES"
    )


# ==========================================
# QUALITY SCORING
# ==========================================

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


# ==========================================
# TARGET AND RISK CALCULATION
# ==========================================

def calculate_trade_levels(row):

    pivot = _number(row.get("Base High"))
    base_low = _number(row.get("Base Low"))
    atr = _number(row.get("Daily ATR14"))
    close = _number(row.get("Daily Close"))

    result = {
        "Entry Price": None,
        "Max Valid Entry Price": None,
        "Stop Loss": None,
        "T1 Target": None,
        "T2 Target": None,
        "T1 Reward %": None,
        "T2 Reward %": None,
        "Reward Risk Ratio": None,
        "T2 Reward Risk Ratio": None,
    }

    if (
        pivot is None
        or base_low is None
        or atr is None
        or close is None
        or pivot <= base_low
        or atr <= 0
        or close <= 0
    ):
        return result

    base_height = pivot - base_low

    if base_height <= 0:
        return result

    stop_loss = pivot - (
        ATR_STOP_MULTIPLIER * atr
    )

    if stop_loss <= 0:
        return result

    status = str(
        row.get("Breakout Status", "")
    ).strip().upper()

    volume_ratio = _number(
        row.get("Daily Volume Ratio")
    )

    setup_score = _number(
        row.get("Setup Score")
    )

    # BUY candidate uses actual breakout close.
    # All other setups use pivot as entry trigger.

    buy_candidate = (
        status == "BREAKOUT CONFIRMED"
        and volume_ratio is not None
        and volume_ratio >= MIN_BREAKOUT_VOLUME
        and setup_score is not None
        and setup_score >= MIN_BUY_SCORE
    )

    entry = close if buy_candidate else pivot

    risk = entry - stop_loss

    if risk <= 0:
        return result

    t1 = pivot + (0.5 * base_height)
    t2 = pivot + base_height

    t1_reward = t1 - entry
    t2_reward = t2 - entry

    if entry <= 0:
        return result

    t1_rr = t1_reward / risk
    t2_rr = t2_reward / risk

    # Maximum next-session entry that preserves the minimum T1 reward/risk.
    max_valid_entry = (
        t1 + (MIN_REWARD_RISK * stop_loss)
    ) / (1 + MIN_REWARD_RISK)

    result.update({
        "Entry Price": round(entry, 2),
        "Max Valid Entry Price": round(max_valid_entry, 2),
        "Stop Loss": round(stop_loss, 2),
        "T1 Target": round(t1, 2),
        "T2 Target": round(t2, 2),
        "T1 Reward %": round(
            (t1_reward / entry) * 100, 2
        ),
        "T2 Reward %": round(
            (t2_reward / entry) * 100, 2
        ),
        "Reward Risk Ratio": round(t1_rr, 2),
        "T2 Reward Risk Ratio": round(t2_rr, 2),
    })

    return result


# ==========================================
# ADD SCANNER DISPLAY COLUMNS
# ==========================================

def add_display_aliases(df):

    # These names match pages/2_Flat_Base.py.

    aliases = {
        "T1 Target": "T1",
        "T2 Target": "T2",
        "Reward Risk Ratio": "T1 RR",
        "T2 Reward Risk Ratio": "T2 RR",
        "Action Reason": "Reason",
    }

    for source, destination in aliases.items():

        if source in df.columns:
            df[destination] = df[source]

    return df


# ==========================================
# ADD SCORES AND TRADE LEVELS
# ==========================================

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

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Ranking cannot run. Missing columns: "
            + ", ".join(missing)
        )

    df["Width Score"] = df[
        "Base Width %"
    ].apply(score_base_width)

    df["Volume Score"] = df[
        "Volume Contraction %"
    ].apply(score_volume_contraction)

    df["Tightening Score"] = df[
        "Progressive Tightening %"
    ].apply(score_progressive_tightening)

    df["Position Score"] = df[
        "Base Position %"
    ].apply(score_base_position)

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

    df["Setup Score"] = df[
        score_columns
    ].sum(axis=1)

    df["Setup Grade"] = df[
        "Setup Score"
    ].apply(
        lambda x: (
            "Strong" if x >= 80 else
            "Good" if x >= 65 else
            "Average" if x >= 50 else
            "Weak"
        )
    )

    trade_levels = df.apply(
        calculate_trade_levels,
        axis=1
    )

    trade_levels_df = pd.DataFrame(
        trade_levels.tolist(),
        index=df.index
    )

    df = pd.concat(
        [df, trade_levels_df],
        axis=1
    )

    return df


# ==========================================
# REWARD / RISK
# ==========================================

def get_reward_risk(row):

    return _number(
        row.get("Reward Risk Ratio")
    )


# ==========================================
# CLASSIFICATION
# ==========================================

def classify_setup(row):

    score = _number(row.get("Setup Score"))
    width = _number(row.get("Base Width %"))
    contraction = _number(row.get("Volume Contraction %"))
    tightening = _number(row.get("Progressive Tightening %"))
    position = _number(row.get("Base Position %"))
    close = _number(row.get("Daily Close"))
    ema20 = _number(row.get("Daily EMA20"))
    base_high = _number(row.get("Base High"))
    volume_ratio = _number(row.get("Daily Volume Ratio"))

    weekly = _is_true(
        row.get("Weekly Trend Confirmed")
    )

    status = str(
        row.get("Breakout Status", "")
    ).strip().upper()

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
        return "HIDDEN", "Range contraction is negative"

    if close < ema20:
        return "HIDDEN", "Price below daily EMA20"

    if position is None or position < 80:
        return "HIDDEN", "Price position inside base is weak"

    if score < MIN_WATCH_SCORE:
        return "HIDDEN", "Setup quality score below threshold"

    pivot_distance = (
        (base_high - close) / base_high
    ) * 100

    # BUY validation:
    # All trade levels must exist and be valid.

    if status == "BREAKOUT CONFIRMED":

        if close <= base_high:
            return "HIDDEN", "Confirmed breakout price not validated"

        if (
            volume_ratio is None
            or volume_ratio < MIN_BREAKOUT_VOLUME
        ):
            return "STRONG WATCH", "Breakout needs stronger volume"

        if score < MIN_BUY_SCORE:
            return "STRONG WATCH", "Breakout quality score below BUY threshold"

        entry = _number(row.get("Entry Price"))
        stop = _number(row.get("Stop Loss"))
        t1 = _number(row.get("T1 Target"))
        t2 = _number(row.get("T2 Target"))
        t1_rr = _number(row.get("Reward Risk Ratio"))
        t2_rr = _number(row.get("T2 Reward Risk Ratio"))

        if any(
            value is None
            for value in (
                entry, stop, t1, t2, t1_rr, t2_rr
            )
        ):
            return "HIDDEN", "Valid targets and risk data required for BUY"

        if (
            entry <= stop
            or t1 <= entry
            or t2 <= entry
            or t2 <= t1
        ):
            return "HIDDEN", "Invalid entry, stop or target levels"

        if t1_rr < MIN_REWARD_RISK:
            return "HIDDEN", "T1 reward/risk below 2:1"

        return (
            "BUY",
            "Confirmed breakout, volume and T1 reward/risk passed"
        )

    # Breakout without volume confirmation.

    if status in (
        "BREAKOUT - LOW VOLUME",
        "BREAKOUT - VOLUME UNAVAILABLE"
    ):

        if (
            -MAX_PIVOT_DISTANCE
            <= pivot_distance
            <= MAX_PIVOT_DISTANCE
        ):
            return "STRONG WATCH", "Breakout awaiting volume confirmation"

        return "HIDDEN", "Price too far from pivot"

    # Base forming near the pivot.

    if status == "BASE FORMING":

        if 0 <= pivot_distance <= MAX_PIVOT_DISTANCE:
            return "STRONG WATCH", "Quality base approaching breakout"

        return "HIDDEN", "Not close enough to breakout pivot"

    return "HIDDEN", "Breakout status not eligible"


# ==========================================
# BUILD CATEGORY WATCHLISTS
# ==========================================

def build_ranked_watchlists(results):

    scored = add_flat_base_scores(results)

    if scored.empty:
        return scored, scored, scored

    required = [
        "Base Duration Weeks",
        "Symbol"
    ]

    missing = [
        column for column in required
        if column not in scored.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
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

    # Compatibility with scanner page.

    scored = add_display_aliases(scored)

    sort_columns = [
        "Setup Score",
        "Base Width %",
        "Volume Contraction %",
        "Progressive Tightening %",
    ]

    ascending = [
        False, True, False, False
    ]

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
            & frame["Action"].isin([
                "BUY", "STRONG WATCH"
            ])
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

        selected["_Action Order"] = selected[
            "Action"
        ].map({
            "BUY": 0,
            "STRONG WATCH": 1
        })

        selected = selected.sort_values(
            ["_Action Order", "Setup Score"],
            ascending=[True, False]
        ).drop(
            columns=["_Action Order"]
        )

        selected = selected.reset_index(drop=True)

        selected.insert(
            0,
            "Rank",
            range(1, len(selected) + 1)
        )

        return selected

    swing = make_category(
        scored,
        SWING_MIN_WEEKS,
        SWING_MAX_WEEKS
    )

    positional = make_category(
        scored,
        POSITIONAL_MIN_WEEKS,
        POSITIONAL_MAX_WEEKS
    )

    return scored, swing, positional
