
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

    # =====================================
    # SAMPLE DATA
    # =====================================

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

    def make_base_scenario(
        self,
        breakout=False,
        volume=100000
    ):

        dates = pd.bdate_range(
            start="2023-01-02",
            periods=700
        )

        # Initial bullish advance
        first_part = np.linspace(80, 140, 350)

        # Gradual price rise during base formation
        second_part = np.linspace(140, 149, 350)

        close = np.concatenate([
            first_part,
            second_part
        ])

        # Default final session remains below base high
        close[-1] = 148.5

        if breakout:
            close[-1] = 152

        volumes = [100000] * 700
        volumes[-1] = volume

        return pd.DataFrame({
            "date": dates,
            "open": close - 0.2,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": volumes
        })

    # =====================================
    # DATA PREPARATION TESTS
    # =====================================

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

    # =====================================
    # VOLUME TESTS
    # =====================================

    def test_volume_ratio(self):

        daily = prepare_daily_data(
            self.make_sample_data(100)
        )

        daily.loc[
            daily.index[-1],
            "Volume"
        ] = 200000

        result = get_daily_volume_ratio(daily)

        self.assertEqual(result, 2.0)

    def test_missing_volume_data(self):

        df = self.make_sample_data(100)
        df["volume"] = 0

        daily = prepare_daily_data(df)

        self.assertIsNone(
            get_daily_volume_ratio(daily)
        )

    # =====================================
    # BASIC DETECTION TEST
    # =====================================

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

    # =====================================
    # CONFIRMED BREAKOUT TEST
    # =====================================

    def test_confirmed_flat_base_breakout(self):

        df = self.make_base_scenario(
            breakout=True,
            volume=200000
        )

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

    # =====================================
    # FALSE BREAKOUT TEST
    # =====================================

    def test_false_breakout(self):

        df = self.make_base_scenario(
            breakout=False,
            volume=200000
        )

        result = detect_flat_base(df)

        self.assertIsNotNone(result)

        self.assertEqual(
            result["Status"],
            "BASE FORMING - WAIT FOR BREAKOUT"
        )

    # =====================================
    # LOW VOLUME BREAKOUT TEST
    # =====================================

    def test_low_volume_breakout(self):

        df = self.make_base_scenario(
            breakout=True,
            volume=120000
        )

        result = detect_flat_base(df)

        self.assertIsNotNone(result)

        self.assertEqual(
            result["Status"],
            "BREAKOUT - VOLUME NOT CONFIRMED"
        )

        self.assertLess(
            result["Daily Volume Ratio"],
            1.5
        )

    # =====================================
    # WEEKLY LOOK-AHEAD TEST
    # =====================================

    def test_breakout_week_excluded_from_base(self):

        df = self.make_base_scenario(
            breakout=True,
            volume=200000
        )

        # Make breakout week's high unusually large
        df.loc[
            df.index[-1],
            "high"
        ] = 180

        result = detect_flat_base(df)

        self.assertIsNotNone(result)

        # Historical base must not include
        # the breakout week's high of 180
        self.assertLess(
            result["Base High"],
            180
        )

        self.assertEqual(
            result["Status"],
            "BREAKOUT CONFIRMED"
        )


if __name__ == "__main__":
    unittest.main()
