import math
import unittest

from long_term_entry_filters import quality_entry_metrics


class QualityEntryFilterTests(unittest.TestCase):
    def setUp(self):
        self.args = dict(
            ema21_now=105, ema21_four_weeks_ago=100,
            candle_high=110, candle_low=100, confirmation_close=109,
            confirmation_volume=1200, prior_20_week_volumes=[1000] * 20,
        )

    def test_passes_all_three_conditions(self):
        result = quality_entry_metrics(**self.args)
        self.assertTrue(result["passes"])
        self.assertTrue(result["ema_rising"])
        self.assertTrue(result["strong_close"])
        self.assertTrue(result["volume_ok"])
        self.assertAlmostEqual(result["close_position"], 0.9)
        self.assertAlmostEqual(result["volume_ratio"], 1.2)

    def test_rejects_flat_or_falling_ema(self):
        args = dict(self.args, ema21_now=100)
        result = quality_entry_metrics(**args)
        self.assertFalse(result["ema_rising"])
        self.assertFalse(result["passes"])

    def test_rejects_close_outside_top_twenty_percent(self):
        args = dict(self.args, confirmation_close=107.9)
        result = quality_entry_metrics(**args)
        self.assertTrue(result["ema_rising"])
        self.assertFalse(result["strong_close"])
        self.assertFalse(result["passes"])

    def test_rejects_volume_below_threshold(self):
        args = dict(self.args, confirmation_volume=1199)
        result = quality_entry_metrics(**args)
        self.assertFalse(result["volume_ok"])
        self.assertFalse(result["passes"])

    def test_prior_volume_must_contain_twenty_valid_weeks(self):
        args = dict(self.args, prior_20_week_volumes=[1000] * 19)
        result = quality_entry_metrics(**args)
        self.assertFalse(result["volume_ok"])
        self.assertTrue(math.isnan(result["volume_ratio"]))

    def test_zero_range_candle_is_rejected(self):
        args = dict(self.args, candle_high=100, candle_low=100, confirmation_close=100)
        result = quality_entry_metrics(**args)
        self.assertFalse(result["strong_close"])
        self.assertFalse(result["passes"])

    def test_zero_prior_average_is_rejected(self):
        args = dict(self.args, prior_20_week_volumes=[0] * 20)
        result = quality_entry_metrics(**args)
        self.assertFalse(result["volume_ok"])
        self.assertFalse(result["passes"])

    def test_missing_volume_does_not_block_ema_only_check(self):
        args = dict(self.args, confirmation_volume=None)
        result = quality_entry_metrics(**args)
        self.assertTrue(result["ema_rising"])
        self.assertFalse(result["volume_ok"])
        self.assertFalse(result["passes"])


if __name__ == "__main__":
    unittest.main()
