
import unittest
import pandas as pd
import numpy as np

from unittest.mock import patch

from pattern_backtest import (
    backtest_vcp,
    vcp_performance_report
)


class TestVCPBacktest(unittest.TestCase):

    def make_sample_data(self, rows=120):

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

    def confirmed_signal(self):

        return {
            "Pattern": "VCP",
            "Status": "BREAKOUT CANDIDATE - CONFIRMED",
            "Pivot": 100,
            "Structure Low": 95,
            "ATR14": 2,
            "Volume Ratio": 1.8
        }

    def test_empty_data_returns_empty_result(self):

        result = backtest_vcp(pd.DataFrame())

        self.assertTrue(result.empty)

    def test_insufficient_data_returns_empty_result(self):

        result = backtest_vcp(
            self.make_sample_data(30)
        )

        self.assertTrue(result.empty)

    def test_invalid_horizon_raises_error(self):

        with self.assertRaises(ValueError):
            backtest_vcp(
                self.make_sample_data(),
                horizons=(0, 5, 10)
            )

    def test_negative_cost_raises_error(self):

        with self.assertRaises(ValueError):
            backtest_vcp(
                self.make_sample_data(),
                round_trip_cost_pct=-0.5
            )

    @patch("pattern_backtest.detect_vcp")
    def test_both_stop_models_generate_trades(self, mock_detect):

        mock_detect.return_value = self.confirmed_signal()

        result = backtest_vcp(
            self.make_sample_data(),
            horizons=(3, 5, 10)
        )

        self.assertFalse(result.empty)

        self.assertEqual(
            set(result["Stop Model"].unique()),
            {
                "MODEL A - 0.5 ATR",
                "MODEL B - 1.0 ATR"
            }
        )

        self.assertEqual(
            set(result["Holding Sessions"].unique()),
            {3, 5, 10}
        )

    @patch("pattern_backtest.detect_vcp")
    def test_stop_prices_are_calculated_correctly(self, mock_detect):

        mock_detect.return_value = self.confirmed_signal()

        result = backtest_vcp(
            self.make_sample_data(),
            horizons=(3,)
        )

        model_a = result[
            result["Stop Model"] == "MODEL A - 0.5 ATR"
        ].iloc[0]

        model_b = result[
            result["Stop Model"] == "MODEL B - 1.0 ATR"
        ].iloc[0]

        self.assertEqual(model_a["Stop Loss"], 94.0)
        self.assertEqual(model_b["Stop Loss"], 93.0)

    @patch("pattern_backtest.detect_vcp")
    def test_next_session_open_is_entry_price(self, mock_detect):

        mock_detect.return_value = self.confirmed_signal()

        data = self.make_sample_data()
        data.loc[70, "Open"] = 105

        result = backtest_vcp(
            data,
            horizons=(3,)
        )

        self.assertEqual(
            result.iloc[0]["Entry Price"],
            105
        )

    @patch("pattern_backtest.detect_vcp")
    def test_normal_stop_loss_exit(self, mock_detect):

        mock_detect.return_value = self.confirmed_signal()

        data = self.make_sample_data()

        # First eligible entry is session 70.
        # Stop for Model A is 94.
        data.loc[71, "Low"] = 93

        result = backtest_vcp(
            data,
            horizons=(3,)
        )

        model_a = result[
            result["Stop Model"] == "MODEL A - 0.5 ATR"
        ].iloc[0]

        self.assertTrue(model_a["Stopped Out"])
        self.assertEqual(model_a["Exit Reason"], "STOP LOSS")
        self.assertEqual(model_a["Exit Price"], 94.0)

    @patch("pattern_backtest.detect_vcp")
    def test_gap_stop_uses_open_price(self, mock_detect):

        mock_detect.return_value = self.confirmed_signal()

        data = self.make_sample_data()

        # Model A stop is 94.
        data.loc[71, "Open"] = 92
        data.loc[71, "Low"] = 91

        result = backtest_vcp(
            data,
            horizons=(3,)
        )

        model_a = result[
            result["Stop Model"] == "MODEL A - 0.5 ATR"
        ].iloc[0]

        self.assertTrue(model_a["Stopped Out"])
        self.assertEqual(model_a["Exit Reason"], "GAP STOP")
        self.assertEqual(model_a["Exit Price"], 92.0)

    @patch("pattern_backtest.detect_vcp")
    def test_duplicate_signals_respect_cooldown(self, mock_detect):

        mock_detect.return_value = self.confirmed_signal()

        result = backtest_vcp(
            self.make_sample_data(120),
            horizons=(3,),
            signal_cooldown_sessions=10
        )

        model_a = result[
            result["Stop Model"] == "MODEL A - 0.5 ATR"
        ]

        signal_indices = (
            model_a["Signal Date"]
            .reset_index(drop=True)
        )

        self.assertGreater(len(signal_indices), 1)

        for index in range(1, len(signal_indices)):
            self.assertGreaterEqual(
                (signal_indices.iloc[index] -
                 signal_indices.iloc[index - 1]).days,
                10
            )

    def test_performance_report_empty_data(self):

        result = vcp_performance_report(pd.DataFrame())

        self.assertTrue(result.empty)

    def test_performance_report_calculates_win_rate(self):

        trades = pd.DataFrame({
            "Stop Model": ["MODEL A - 0.5 ATR"] * 4,
            "Holding Sessions": [3, 3, 3, 3],
            "Net Return %": [5.0, 3.0, -2.0, -1.0],
            "MFE %": [6.0, 4.0, 1.0, 2.0],
            "MAE %": [-1.0, -2.0, -4.0, -3.0],
            "Stopped Out": [False, False, True, True]
        })

        result = vcp_performance_report(trades)

        self.assertEqual(result.iloc[0]["Total Trades"], 4)
        self.assertEqual(result.iloc[0]["Win Rate %"], 50.0)
        self.assertEqual(result.iloc[0]["Stopped Out"], 2)


if __name__ == "__main__":
    unittest.main()
