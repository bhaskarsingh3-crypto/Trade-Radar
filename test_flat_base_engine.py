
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

        result = prepare_daily_data(
            self.make_sample_data()
        )

        self.assertIsNotNone(result)
        self.assertIn("EMA20", result.columns)
        self.assertIn("EMA50", result.columns)
        self.assertIn("ATR14", result.columns)

    def test_weekly_data_preparation(self):

        daily = prepare_daily_data(
            self.make_sample_data()
        )

        weekly = prepare_weekly_data(daily)

        self.assertIsNotNone(weekly)
        self.assertIn("EMA20", weekly.columns)
        self.assertIn("EMA50", weekly.columns)
        self.assertGreaterEqual(len(weekly), 65)

    def test_volume_ratio(self):

        daily = prepare_daily_data(
            self.make_sample_data(100)
        )

        daily.loc[daily.index[-1], "Volume"] = 200000

        result = get_daily_volume_ratio(daily)

        self.assertEqual(result, 2.0)

    def test_missing_volume_data(self):

        df = self.make_sample_data(100)
        df["volume"] = 0

        daily = prepare_daily_data(df)

        self.assertIsNone(
            get_daily_volume_ratio(daily)
        )

    def test_flat_base_output(self):

        result = detect_flat_base(
            self.make_sample_data()
        )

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

    def test_confirmed_flat_base_breakout(self):

        dates = pd.bdate_range(
            start="2023-01-02",
            periods=700
        )

        # Initial bullish advance
        first_part = np.linspace(80, 140, 350)

        # Gradual, relatively tight base
        second_part = np.linspace(140, 150, 350)

        close = np.concatenate([
            first_part,
            second_part
        ])

        # Create breakout on latest session
        close[-1] = 155

        df = pd.DataFrame({
            "date": dates,
            "open": close - 0.5,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": [100000] * 699 + [200000]
        })

        result = detect_flat_base(df)

        self.assertIsNotNone(result)

        self.assertEqual(
            result["Pattern"],
            "FLAT BASE"
        )

        self.assertEqual(
            result["Status"],
            "BREAKOUT CONFIRMED"
        )

        self.assertGreaterEqual(
            result["Daily Volume Ratio"],
            1.5
        )


if __name__ == "__main__":
    unittest.main()
