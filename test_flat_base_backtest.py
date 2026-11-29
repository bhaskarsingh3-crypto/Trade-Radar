

import unittest
import pandas as pd

from unittest.mock import patch

from flat_base_backtest import (
    prepare_backtest_data,
    backtest_flat_base,
    flat_base_performance_report
)


class TestFlatBaseBacktest(unittest.TestCase):

    def make_data(self, rows=450):

        dates = pd.bdate_range(
            start="2024-01-01",
            periods=rows
        )

        close = [120.0] * rows

        return pd.DataFrame({
            "date": dates,
            "open": close,
            "high": [122.0] * rows,
            "low": [118.0] * rows,
            "close": close,
            "volume": [100000] * rows
        })

    def make_setup(self):

        return {
            "Pattern": "FLAT BASE",
            "Status": "BREAKOUT CONFIRMED",
            "Base Duration Weeks": 20,
            "Base High": 110.0,
            "Base Low": 100.0,
            "Base Width %": 10.0,
            "Daily Volume Ratio": 2.0,
            "Daily ATR14": 10.0
        }

    # =====================================
    # DATA PREPARATION
    # =====================================

    def test_empty_data(self):

        self.assertIsNone(
            prepare_backtest_data(pd.DataFrame())
        )

    def test_insufficient_history(self):

        df = self.make_data(100)

        self.assertIsNone(
            prepare_backtest_data(df)
        )

    def test_valid_data(self):

        df = self.make_data()

        result = prepare_backtest_data(df)

        self.assertIsNotNone(result)
        self.assertIn("Date", result.columns)
        self.assertIn("Close", result.columns)

    # =====================================
    # INPUT VALIDATION
    # =====================================

    def test_invalid_horizon(self):

        with self.assertRaises(ValueError):

            backtest_flat_base(
                self.make_data(),
                horizons=(0,)
            )

    def test_negative_trading_cost(self):

        with self.assertRaises(ValueError):

            backtest_flat_base(
                self.make_data(),
                round_trip_cost_pct=-0.1
            )

    # =====================================
    # STOP LOSS TEST
    # =====================================

    @patch("flat_base_backtest.detect_flat_base")
    def test_stop_loss_execution(self, mock_detect):

        df = self.make_data()

        # Signal on first eligible day
        df.loc[352, "low"] = 104.0

        mock_detect.side_effect = (
            lambda data:
            self.make_setup()
            if len(data) == 351
            else None
        )

        trades = backtest_flat_base(
            df,
            horizons=(5,)
        )

        model_a = trades[
            trades["Stop Model"] == "MODEL A - 0.5 ATR"
        ]

        self.assertFalse(model_a.empty)

        trade = model_a.iloc[0]

        self.assertEqual(
            trade["Exit Reason"],
            "STOP LOSS"
        )

        self.assertEqual(
            trade["Exit Price"],
            105.0
        )

        self.assertEqual(
            trade["Actual Holding Sessions"],
            2
        )

    # =====================================
    # GAP STOP TEST
    # =====================================

    @patch("flat_base_backtest.detect_flat_base")
    def test_gap_stop_execution(self, mock_detect):

        df = self.make_data()

        df.loc[352, "open"] = 102.0
        df.loc[352, "low"] = 100.0

        mock_detect.side_effect = (
            lambda data:
            self.make_setup()
            if len(data) == 351
            else None
        )

        trades = backtest_flat_base(
            df,
            horizons=(5,)
        )

        model_a = trades[
            trades["Stop Model"] == "MODEL A - 0.5 ATR"
        ]

        trade = model_a.iloc[0]

        self.assertEqual(
            trade["Exit Reason"],
            "GAP STOP"
        )

        self.assertEqual(
            trade["Exit Price"],
            102.0
        )

        self.assertEqual(
            trade["Actual Holding Sessions"],
            2
        )

    # =====================================
    # TIME EXIT TEST
    # =====================================

    @patch("flat_base_backtest.detect_flat_base")
    def test_time_exit_holding_period(self, mock_detect):

        df = self.make_data()

        mock_detect.side_effect = (
            lambda data:
            self.make_setup()
            if len(data) == 351
            else None
        )

        trades = backtest_flat_base(
            df,
            horizons=(5,)
        )

        model_a = trades[
            trades["Stop Model"] == "MODEL A - 0.5 ATR"
        ]

        trade = model_a.iloc[0]

        self.assertEqual(
            trade["Exit Reason"],
            "TIME EXIT"
        )

        self.assertEqual(
            trade["Actual Holding Sessions"],
            5
        )

    # =====================================
    # TRANSACTION COST TEST
    # =====================================

    @patch("flat_base_backtest.detect_flat_base")
    def test_transaction_cost(self, mock_detect):

        df = self.make_data()

        mock_detect.side_effect = (
            lambda data:
            self.make_setup()
            if len(data) == 351
            else None
        )

        trades = backtest_flat_base(
            df,
            horizons=(5,),
            round_trip_cost_pct=0.25
        )

        model_a = trades[
            trades["Stop Model"] == "MODEL A - 0.5 ATR"
        ]

        trade = model_a.iloc[0]

        self.assertEqual(
            trade["Gross Return %"],
            0.0
        )

        self.assertEqual(
            trade["Net Return %"],
            -0.25
        )

    # =====================================
    # PERFORMANCE REPORT TEST
    # =====================================

    def test_performance_report(self):

        trades = pd.DataFrame({

            "Stop Model": [
                "MODEL A - 0.5 ATR",
                "MODEL A - 0.5 ATR",
                "MODEL B - 1.0 ATR",
                "MODEL B - 1.0 ATR"
            ],

            "Holding Sessions": [5, 5, 10, 10],

            "Net Return %": [2.0, -1.0, 3.0, -1.0],

            "Stopped Out": [False, True, False, True]

        })

        report = flat_base_performance_report(trades)

        self.assertEqual(len(report), 2)

        self.assertIn("Win Rate %", report.columns)
        self.assertIn("Profit Factor", report.columns)

        first = report.iloc[0]

        self.assertEqual(
            first["Total Trades"],
            2
        )

        self.assertEqual(
            first["Win Rate %"],
            50.0
        )

    def test_empty_performance_report(self):

        result = flat_base_performance_report(
            pd.DataFrame()
        )

        self.assertTrue(result.empty)


if __name__ == "__main__":
    unittest.main()
