"""Pure helpers for the optional Long-Term Stock Tracker entry filter."""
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
    """Return filter metrics; prior volume sample excludes confirmation week."""
    values = (
        ema21_now, ema21_four_weeks_ago, candle_high, candle_low,
        confirmation_close, confirmation_volume,
    )
    if any(value is None for value in values):
        return {"close_position": math.nan, "volume_ratio": math.nan, "passes": False}

    try:
        ema_now, ema_old, high, low, close, volume = map(float, values)
        prior_volumes = [float(v) for v in prior_20_week_volumes if v is not None and math.isfinite(float(v))]
    except (TypeError, ValueError):
        return {"close_position": math.nan, "volume_ratio": math.nan, "passes": False}

    candle_range = high - low
    close_position = (close - low) / candle_range if candle_range > 0 else math.nan
    prior_average = mean(prior_volumes) if len(prior_volumes) == 20 else math.nan
    volume_ratio = volume / prior_average if math.isfinite(prior_average) and prior_average > 0 else math.nan

    passes = (
        all(math.isfinite(v) for v in (ema_now, ema_old))
        and ema_now > ema_old
        and math.isfinite(close_position) and 0.80 <= close_position <= 1.0
        and math.isfinite(volume_ratio) and volume_ratio >= 1.20
        and math.isfinite(volume) and volume >= 0
    )
    return {
        "close_position": close_position,
        "volume_ratio": volume_ratio,
        "passes": passes,
    }
