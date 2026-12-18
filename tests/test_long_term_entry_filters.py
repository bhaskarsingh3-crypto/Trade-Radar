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
        self.assertAlmostEqual(result["close_position"], 0.9)
        self.assertAlmostEqual(result["volume_ratio"], 1.2)

    def test_rejects_flat_or_falling_ema(self):
        args = dict(self.args, ema21_now=100)
        self.assertFalse(quality_entry_metrics(**args)["passes"])

    def test_rejects_close_outside_top_twenty_percent(self):
        args = dict(self.args, confirmation_close=107.9)
        self.assertFalse(quality_entry_metrics(**args)["passes"])

    def test_rejects_volume_below_threshold(self):
        args = dict(self.args, confirmation_volume=1199)
        self.assertFalse(quality_entry_metrics(**args)["passes"])

    def test_prior_volume_must_contain_twenty_valid_weeks(self):
        args = dict(self.args, prior_20_week_volumes=[1000] * 19)
        result = quality_entry_metrics(**args)
        self.assertFalse(result["passes"])
        self.assertTrue(math.isnan(result["volume_ratio"]))

    def test_zero_range_candle_is_rejected(self):
        args = dict(self.args, candle_high=100, candle_low=100, confirmation_close=100)
        self.assertFalse(quality_entry_metrics(**args)["passes"])

    def test_zero_prior_average_is_rejected(self):
        args = dict(self.args, prior_20_week_volumes=[0] * 20)
        self.assertFalse(quality_entry_metrics(**args)["passes"])

    def test_missing_volume_is_rejected(self):
        args = dict(self.args, confirmation_volume=None)
        self.assertFalse(quality_entry_metrics(**args)["passes"])


if __name__ == "__main__":
    unittest.main()
