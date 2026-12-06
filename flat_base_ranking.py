
import pandas as pd


# ==========================================
# FLAT BASE RANKING ENGINE V1
# Independent scoring layer
# Does not change base detection rules
# ==========================================

SCORE_WEIGHTS = {
    "Base Width": 25,
    "Volume Contraction": 20,
    "Progressive Tightening": 15,
    "Base Position": 15,
    "Weekly Trend": 15,
    "Daily EMA20": 10,
}


def _number(value):
    """Safely convert a value to a number."""
    try:
        result = pd.to_numeric(value, errors="coerce")
        return float(result) if pd.notna(result) else None
    except (TypeError, ValueError):
        return None


def _is_true(value):
    """Handle both boolean and text TRUE values."""
    if isinstance(value, bool):
        return value

    return str(value).strip().upper() in (
        "TRUE", "1", "YES"
    )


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
    if value >= 0:
        return 8

    return 0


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
    """
    Add component scores and total Setup Score.
    Original detection columns are preserved.
    """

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

    df["Setup Grade"] = pd.cut(
        df["Setup Score"],
        bins=[-1, 49, 64, 79, 100],
        labels=[
            "Weak",
            "Average",
            "Good",
            "Strong"
        ]
    ).astype(str)

    return df


def build_ranked_watchlists(results):
    """
    Create separate Swing and Positional watchlists.
    Each stock appears once in each category.
    The highest-scoring duration is retained.
    """

    scored = add_flat_base_scores(results)

    if scored.empty:
        return scored, scored, scored

    if "Base Duration Weeks" not in scored.columns:
        raise ValueError(
            "Missing Base Duration Weeks column."
        )

    if "Symbol" not in scored.columns:
        raise ValueError("Missing Symbol column.")

    scored["Base Duration Weeks"] = pd.to_numeric(
        scored["Base Duration Weeks"],
        errors="coerce"
    )

    sort_columns = [
        "Setup Score",
        "Base Width %",
        "Volume Contraction %",
        "Progressive Tightening %",
    ]

    ascending = [False, True, False, False]

    if "Signal Date" in scored.columns:
        sort_columns.append("Signal Date")
        ascending.append(False)

    scored = scored.sort_values(
        sort_columns,
        ascending=ascending,
        na_position="last"
    ).reset_index(drop=True)

    swing = scored[
        scored["Base Duration Weeks"].between(20, 40)
    ].copy()

    positional = scored[
        scored["Base Duration Weeks"].between(40, 100)
    ].copy()

    swing = swing.drop_duplicates(
        subset=["Symbol"],
        keep="first"
    ).reset_index(drop=True)

    positional = positional.drop_duplicates(
        subset=["Symbol"],
        keep="first"
    ).reset_index(drop=True)

    swing.insert(
        0,
        "Rank",
        range(1, len(swing) + 1)
    )

    positional.insert(
        0,
        "Rank",
        range(1, len(positional) + 1)
    )

    return scored, swing, positional
