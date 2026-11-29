

import unittest
import pandas as pd
from unittest.mock import patch

from flat_base_entry_extension_backtest import (
    backtest_entry_extension,
    entry_extension_performance_report,
    ENTRY_MODELS,
)


class TestEntryExtensionBacktest(unittest.TestCase):

    def make_sample_data(self):
        dates = pd.bdate_range(
            start="2024-01-01",
            periods=400
        )

        df = pd.DataFrame({
            "Date": dates,
            "Open": [101.5] * 400,
            "High": [103.0] * 400,
            "Low": [99.0] * 400,
            "Close": [102.0] * 400,
            "Volume": [100000] * 400,
        })

        return df

    def make_signal(self):
        return {
            "Pattern": "Flat Base",
            "Base High": 100.0,
            "Daily ATR14": 5.0,
            "Base Duration Weeks": 30,
            "Daily Volume Ratio": 2.0,
        }

    @patch(
        "flat_base_entry_extension_backtest.detect_historical_signals"
    )
    @patch(
        "flat_base_entry_extension_backtest.prepare_backtest_data"
    )
    def test_entry_extension_limits(
        self,
        mock_prepare,
        mock_signals
    ):
        df = self.make_sample_data()

        mock_prepare.return_value = df
        mock_signals.return_value = {
            350: self.make_signal()
        }

        trades = backtest_entry_extension(
            df,
            horizons=(5,)
        )

        self.assertFalse(trades.empty)

        models_with_trades = set(
            trades["Entry Model"].unique()
        )

        self.assertIn(
            "MODEL A - NO RESTRICTION",
            models_with_trades
        )

        self.assertNotIn(
            "MODEL B - MAX 1 PCT",
            models_with_trades
        )

        self.assertIn(
            "MODEL C - MAX 2 PCT",
            models_with_trades
        )

        self.assertIn(
            "MODEL D - MAX 3 PCT",
            models_with_trades
        )

    def test_entry_model_definitions(self):
        self.assertIsNone(
            ENTRY_MODELS["MODEL A - NO RESTRICTION"]
        )

        self.assertEqual(
            ENTRY_MODELS["MODEL B - MAX 1 PCT"],
            1.0
        )

        self.assertEqual(
            ENTRY_MODELS["MODEL C - MAX 2 PCT"],
            2.0
        )

        self.assertEqual(
            ENTRY_MODELS["MODEL D - MAX 3 PCT"],
            3.0
        )

    def test_performance_report(self):
        sample_trades = pd.DataFrame({
            "Entry Model": [
                "MODEL A - NO RESTRICTION",
                "MODEL A - NO RESTRICTION",
            ],
            "Stop Model": [
                "MODEL A - 0.5 ATR",
                "MODEL A - 0.5 ATR",
            ],
            "Holding Sessions": [5, 5],
            "Stopped Out": [False, True],
            "Win": [True, False],
            "Net Return %": [4.0, -2.0],
        })

        report = entry_extension_performance_report(
            sample_trades
        )

        self.assertFalse(report.empty)

        self.assertEqual(
            int(report.iloc[0]["Total Trades"]),
            2
        )


if __name__ == "__main__":
    unittest.main()
