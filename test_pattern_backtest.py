
import unittest
import pandas as pd
import numpy as np

from unittest.mock import patch

from pattern_backtest import (
    backtest_vcp,
    vcp_performance_report
)


class TestVCPBacktest(unittest.TestCase):

    def make_sample_data(self, rows=100):

        dates = pd.date_range(
            start="2025-01-01",
            periods=rows,
            freq="B"
        )

        close = np.full(rows, 100.0)

        return pd.DataFrame({
            "Date": dates,
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": np.full(rows, 100000)
        })

    def test_empty_data_returns_empty_result(self):

        result = backtest_vcp(
            pd.DataFrame()
        )

        self.assertTrue(result.empty)

    def test_insufficient_data_returns_empty_result(self):

        data = self.make_sample_data(30)

        result = backtest_vcp(data)

        self.assertTrue(result.empty)

    def test_invalid_horizon_raises_error(self):

        data = self.make_sample_data()

        with self.assertRaises(ValueError):
            backtest_vcp(
                data,
                horizons=(0, 5, 10)
            )

    def test_negative_cost_raises_error(self):

        data = self.make_sample_data()

        with self.assertRaises(ValueError):
            backtest_vcp(
                data,
                round_trip_cost_pct=-0.5
            )

    @patch("pattern_backtest.detect_vcp")
    def test_confirmed_signals_generate_trades(
        self,
        mock_detect
    ):

        mock_detect.return_value = {
            "Pattern": "VCP",
            "Status": "BREAKOUT CANDIDATE - CONFIRMED",
            "Pivot": 100,
            "Volume Ratio": 1.8
        }

        data = self.make_sample_data(100)

        result = backtest_vcp(
            data,
            horizons=(3, 5, 10)
        )

        self.assertFalse(result.empty)

        self.assertIn(
            "Net Return %",
            result.columns
        )

        self.assertIn(
            "Holding Sessions",
            result.columns
        )

        self.assertEqual(
            set(result["Holding Sessions"].unique()),
            {3, 5, 10}
        )

    @patch("pattern_backtest.detect_vcp")
    def test_next_session_open_is_entry_price(
        self,
        mock_detect
    ):

        mock_detect.return_value = {
            "Pattern": "VCP",
            "Status": "BREAKOUT CANDIDATE - CONFIRMED",
            "Pivot": 100,
            "Volume Ratio": 1.8
        }

        data = self.make_sample_data(100)

        data.loc[70, "Open"] = 105

        result = backtest_vcp(
            data,
            horizons=(3,)
        )

        first_trade = result.iloc[0]

        self.assertEqual(
            first_trade["Entry Price"],
            105
        )
            @patch("pattern_backtest.detect_vcp")
    def test_invalid_candle_does_not_misalign_entry(
        self,
        mock_detect
    ):

        mock_detect.return_value = {
            "Pattern": "VCP",
            "Status": "BREAKOUT CANDIDATE - CONFIRMED",
            "Pivot": 100,
            "Volume Ratio": 1.8
        }

        data = self.make_sample_data(100)

        # Insert one invalid candle.
        data.loc[10, "Close"] = np.nan

        # This should be the next-session entry.
        data.loc[71, "Open"] = 105

        result = backtest_vcp(
            data,
            horizons=(3,)
        )

        self.assertFalse(result.empty)

        first_trade = result.iloc[0]

        self.assertEqual(
            first_trade["Entry Price"],
            105
        )

        self.assertEqual(
            first_trade["Entry Date"],
            data.loc[71, "Date"]
        )

    def test_performance_report_empty_data(self):

        result = vcp_performance_report(
            pd.DataFrame()
        )

        self.assertTrue(result.empty)

    def test_performance_report_calculates_win_rate(self):

        trades = pd.DataFrame({
            "Holding Sessions": [3, 3, 3, 3],
            "Net Return %": [5.0, 3.0, -2.0, -1.0],
            "MFE %": [6.0, 4.0, 1.0, 2.0],
            "MAE %": [-1.0, -2.0, -4.0, -3.0]
        })

        result = vcp_performance_report(trades)

        self.assertEqual(
            result.iloc[0]["Total Trades"],
            4
        )

        self.assertEqual(
            result.iloc[0]["Win Rate %"],
            50.0
        )


if __name__ == "__main__":
    unittest.main()

