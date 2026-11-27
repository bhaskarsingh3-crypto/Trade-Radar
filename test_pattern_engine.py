

import unittest
import pandas as pd
import numpy as np

from pattern_engine import (
    prepare_pattern_data,
    detect_chart_patterns,
    get_breakout_status
)


class TestPatternEngine(unittest.TestCase):

    def make_sample_data(self, rows=100):
        """
        Creates basic synthetic OHLCV data
        for testing the engine's data handling.
        """

        dates = pd.date_range(
            start="2025-01-01",
            periods=rows,
            freq="B"
        )

        close = np.linspace(100, 120, rows)

        return pd.DataFrame({
            "Date": dates,
            "Open": close - 0.5,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": np.full(rows, 100000)
        })

    def test_insufficient_history_returns_none(self):
        data = self.make_sample_data(30)

        result = prepare_pattern_data(data)

        self.assertIsNone(result)

    def test_valid_data_is_prepared(self):
        data = self.make_sample_data(100)

        result = prepare_pattern_data(data)

        self.assertIsNotNone(result)
        self.assertIn("EMA20", result.columns)
        self.assertIn("EMA50", result.columns)
        self.assertIn("ATR14", result.columns)

    def test_missing_required_columns_returns_none(self):
        data = pd.DataFrame({
            "Open": [100, 101],
            "Close": [101, 102]
        })

        result = prepare_pattern_data(data)

        self.assertIsNone(result)

    def test_insufficient_history_has_no_patterns(self):
        data = self.make_sample_data(30)

        result = detect_chart_patterns(data)

        self.assertEqual(result, [])

    def test_breakout_without_close_above_pivot(self):
        result = get_breakout_status(
            close=100,
            pivot=105,
            volume_ratio=2.0
        )

        self.assertEqual(
            result,
            "WATCH - WAIT FOR BREAKOUT"
        )

    def test_breakout_without_volume_confirmation(self):
        result = get_breakout_status(
            close=110,
            pivot=105,
            volume_ratio=1.2
        )

        self.assertEqual(
            result,
            "BREAKOUT - VOLUME NOT CONFIRMED"
        )

    def test_breakout_with_volume_confirmation(self):
        result = get_breakout_status(
            close=110,
            pivot=105,
            volume_ratio=1.8
        )

        self.assertEqual(
            result,
            "BREAKOUT CANDIDATE - CONFIRMED"
        )

    def test_missing_volume_is_not_confirmed(self):
        result = get_breakout_status(
            close=110,
            pivot=105,
            volume_ratio=None
        )

        self.assertEqual(
            result,
            "BREAKOUT - VOLUME DATA UNAVAILABLE"
        )


if __name__ == "__main__":
    unittest.main()
