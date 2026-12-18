"""Pure helpers for optional Long-Term Stock Tracker entry filters."""
import math
from statistics import mean


def quality_entry_metrics(
    ema21_now,
    ema21_four_weeks_ago,
    candle_high,
    candle_low,
    confirmation_close,
    confirmation_volume,
    prior_20_week_volumes,
):
    """Return independent filter checks; prior volume excludes confirmation week."""
    try:
        ema_now = float(ema21_now)
        ema_old = float(ema21_four_weeks_ago)
        ema_rising = math.isfinite(ema_now) and math.isfinite(ema_old) and ema_now > ema_old
    except (TypeError, ValueError):
        ema_rising = False

    try:
        high, low, close = map(float, (candle_high, candle_low, confirmation_close))
        candle_range = high - low
        close_position = (close - low) / candle_range if candle_range > 0 else math.nan
    except (TypeError, ValueError):
        close_position = math.nan

    strong_close = math.isfinite(close_position) and 0.80 <= close_position <= 1.0

    try:
        volume = float(confirmation_volume)
        prior_volumes = [float(v) for v in prior_20_week_volumes]
        prior_average = mean(prior_volumes) if (
            len(prior_volumes) == 20 and all(math.isfinite(v) for v in prior_volumes)
        ) else math.nan
        volume_ratio = volume / prior_average if (
            math.isfinite(volume) and math.isfinite(prior_average) and prior_average > 0
        ) else math.nan
    except (TypeError, ValueError):
        volume_ratio = math.nan

    volume_ok = math.isfinite(volume_ratio) and volume_ratio >= 1.20
    return {
        "ema_rising": ema_rising,
        "strong_close": strong_close,
        "volume_ok": volume_ok,
        "close_position": close_position,
        "volume_ratio": volume_ratio,
        "passes": ema_rising and strong_close and volume_ok,
    }
