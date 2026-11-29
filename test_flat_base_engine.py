

import unittest
import pandas as pd
import numpy as np

from flat_base_engine import (
    prepare_daily_data,
    prepare_weekly_data,
    get_daily_volume_ratio,
    detect_flat_base
)


class TestFlatBaseEngine(unittest.TestCase):

    def make_sample_data(self, rows=700):

        dates = pd.bdate_range(
            start="2023-01-02",
            periods=rows
        )

        close = np.linspace(100, 150, rows)

        return pd.DataFrame({
            "date": dates,
            "open": close - 0.5,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": [100000] * rows
        })

    def test_empty_data(self):

        self.assertIsNone(
            prepare_daily_data(pd.DataFrame())
        )

    def test_missing_columns(self):

        df = pd.DataFrame({
            "date": pd.date_range(
                "2025-01-01",
                periods=150
            ),
            "close": range(100, 250)
        })

        self.assertIsNone(
            prepare_daily_data(df)
        )

    def test_insufficient_history(self):

        df = self.make_sample_data(50)

        self.assertIsNone(
            prepare_daily_data(df)
        )

    def test_daily_data_preparation(self):

        df = self.make_sample_data()

        result = prepare_daily_data(df)

        self.assertIsNotNone(result)

        self.assertIn("EMA20", result.columns)
        self.assertIn("EMA50", result.columns)
        self.assertIn("ATR14", result.columns)

    def test_weekly_data_preparation(self):

        df = self.make_sample_data()

        daily = prepare_daily_data(df)

        weekly = prepare_weekly_data(daily)

        self.assertIsNotNone(weekly)

        self.assertIn("EMA20", weekly.columns)
        self.assertIn("EMA50", weekly.columns)

        self.assertGreaterEqual(len(weekly), 65)

    def test_volume_ratio(self):

        df = self.make_sample_data(100)

        df.loc[79, "volume"] = 200000

        result = get_daily_volume_ratio(df)

        self.assertIsNotNone(result)
        self.assertGreater(result, 1.0)

    def test_missing_volume_data(self):

        df = self.make_sample_data(100)

        df["volume"] = 0

        self.assertIsNone(
            get_daily_volume_ratio(df)
        )

    def test_flat_base_returns_valid_result_or_none(self):

        df = self.make_sample_data()

        result = detect_flat_base(df)

        if result is not None:

            self.assertEqual(
                result["Pattern"],
                "FLAT BASE"
            )

            self.assertIn(
                "Base Duration Weeks",
                result
            )

            self.assertIn(
                "Base Width %",
                result
            )

            self.assertIn(
                "Status",
                result
            )


if __name__ == "__main__":
    unittest.main()
