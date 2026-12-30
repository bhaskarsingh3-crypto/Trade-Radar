import unittest
from unittest.mock import patch

import pandas as pd

import combined_scanner


class FakeKite:
    def instruments(self, exchange):
        assert exchange == "NFO"
        return [
            {"name": "AAA", "instrument_type": "FUT"},
            {"name": "BBB", "instrument_type": "FUT"},
        ]


class CombinedScannerTests(unittest.TestCase):
    @patch("combined_scanner.time.sleep")
    @patch("combined_scanner.get_live_prices", return_value={"AAA": 101.0, "BBB": 202.0})
    @patch("combined_scanner.build_long_term_scan", return_value=(pd.DataFrame(), pd.DataFrame(), 2))
    @patch("combined_scanner.build_momentum_ranking", return_value=pd.DataFrame())
    @patch("combined_scanner.calculate_stock_metrics", side_effect=lambda symbol, daily: ({"Symbol": symbol}, None))
    @patch("combined_scanner.completed_daily_data", side_effect=lambda candles: pd.DataFrame(candles))
    @patch("combined_scanner.get_historical_data")
    @patch("combined_scanner.get_instrument_token", side_effect=lambda kite, symbol: 100 if symbol == "AAA" else 200)
    @patch("combined_scanner.get_long_term_stocks", return_value=["AAA", "BBB"])
    @patch("combined_scanner.get_nifty200_stocks", return_value=["AAA", "BBB"])
    def test_one_history_download_per_symbol_feeds_three_scanners(
        self, universe, long_term_universe, token, history, completed, metrics,
        momentum_rank, long_term_scan, live_prices, sleep
    ):
        candles = [{"date": pd.Timestamp("2026-12-29"), "open": 100,
                    "high": 102, "low": 99, "close": 101, "volume": 1000}]
        history.return_value = candles

        result = combined_scanner.run_all_scanners(FakeKite())

        self.assertEqual(history.call_count, 2)
        self.assertEqual(completed.call_count, 2)
        self.assertEqual(metrics.call_count, 2)
        self.assertEqual(set(result["swing_daily_history"]), {"AAA", "BBB"})
        self.assertEqual(result["stocks_count"], 2)
        self.assertIn("momentum_results", result)
        self.assertIn("lt_signals", result)
        self.assertNotIn("trade_radar_results", result)
        self.assertNotIn("flat_base_scan_summary", result)

    @patch("combined_scanner.time.sleep")
    @patch("combined_scanner.get_live_prices", return_value={})
    @patch("combined_scanner.build_long_term_scan", return_value=(pd.DataFrame(), pd.DataFrame(), 1))
    @patch("combined_scanner.build_momentum_ranking", return_value=pd.DataFrame())
    @patch("combined_scanner.completed_daily_data", return_value=pd.DataFrame())
    @patch("combined_scanner.get_historical_data", side_effect=RuntimeError("history unavailable"))
    @patch("combined_scanner.get_instrument_token", return_value=100)
    @patch("combined_scanner.get_long_term_stocks", return_value=["AAA"])
    @patch("combined_scanner.get_nifty200_stocks", return_value=["AAA"])
    def test_history_failure_is_reported_without_legacy_scanner_results(
        self, universe, long_term_universe, token, history, completed,
        momentum_rank, long_term_scan, live_prices, sleep
    ):
        result = combined_scanner.run_all_scanners(FakeKite())
        self.assertEqual(len(result["lt_errors"]), 1)
        self.assertEqual(len(result["momentum_errors"]), 1)
        self.assertNotIn("trade_radar_errors", result)
        self.assertNotIn("flat_base_errors", result)


if __name__ == "__main__":
    unittest.main()
