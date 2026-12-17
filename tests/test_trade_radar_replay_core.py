import pandas as pd

from research.trade_radar_replay_core import (
    completed_weekly_asof,
    ema20_distance_score,
)


def sample_daily():
    dates = pd.bdate_range("2026-12-07", "2026-12-18")
    return pd.DataFrame({
        "date": dates,
        "open": range(100, 100 + len(dates)),
        "high": range(101, 101 + len(dates)),
        "low": range(99, 99 + len(dates)),
        "close": range(100, 100 + len(dates)),
        "volume": [1000] * len(dates),
    })


def test_friday_after_close_includes_current_week():
    df = sample_daily()
    result = completed_weekly_asof(
        df, pd.Timestamp("2026-12-18 16:00", tz="Asia/Kolkata")
    )
    assert result["date"].dt.date.max().isoformat() == "2026-12-18"


def test_friday_before_close_excludes_current_week():
    df = sample_daily()
    result = completed_weekly_asof(
        df, pd.Timestamp("2026-12-18 15:30", tz="Asia/Kolkata")
    )
    assert result["date"].dt.date.max().isoformat() == "2026-12-11"


def test_thursday_excludes_current_partial_week():
    df = sample_daily()
    result = completed_weekly_asof(
        df, pd.Timestamp("2026-12-17 16:00", tz="Asia/Kolkata")
    )
    assert result["date"].dt.date.max().isoformat() == "2026-12-11"


def test_ema20_distance_score_bands():
    assert ema20_distance_score(6) == (10, "EMA20 entry zone +10")
    assert ema20_distance_score(4.5) == (5, "Acceptable EMA20 distance +5")
    assert ema20_distance_score(2) == (5, "Price above EMA20 +5")
    assert ema20_distance_score(-1) == (0, None)
