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
    @patch("combined_scanner.build_ranked_watchlists")
    @patch("combined_scanner.build_momentum_ranking", return_value=pd.DataFrame())
    @patch("combined_scanner.calculate_stock_metrics", side_effect=lambda symbol, daily: ({"Symbol": symbol}, None))
    @patch("combined_scanner.completed_daily_data", side_effect=lambda candles: pd.DataFrame(candles))
    @patch("combined_scanner.scan_flat_base_stock", side_effect=lambda kite, symbol, candles, token=None: (pd.DataFrame(), "No qualifying base"))
    @patch("combined_scanner.scan_trade_radar_stock", side_effect=lambda kite, symbol, candles, token=None: {"Stock": symbol, "Signal": "BUY", "Rank Score": 90})
    @patch("combined_scanner.get_historical_data")
    @patch("combined_scanner.get_instrument_token", side_effect=lambda kite, symbol: 100 if symbol == "AAA" else 200)
    @patch("combined_scanner.get_long_term_stocks", return_value=["AAA", "BBB"])
    @patch("combined_scanner.get_nifty200_stocks", return_value=["AAA", "BBB"])
    def test_one_history_download_per_symbol_is_reused_by_all_engines(
        self, long_term_universe, universe, token, history, trade, flat, completed, metrics,
        momentum_rank, flat_rank, live_prices, sleep
    ):
        candles = [{"date": pd.Timestamp("2026-12-10"), "open": 100,
                    "high": 102, "low": 99, "close": 101, "volume": 1000}]
        history.return_value = candles
        flat_rank.return_value = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())

        result = combined_scanner.run_all_scanners(FakeKite())

        self.assertEqual(history.call_count, 2)
        self.assertEqual(trade.call_count, 2)
        self.assertEqual(flat.call_count, 2)
        self.assertEqual(completed.call_count, 2)
        self.assertEqual([call.kwargs["token"] for call in trade.call_args_list], [100, 200])
        self.assertEqual([call.kwargs["token"] for call in flat.call_args_list], [100, 200])
        self.assertEqual(trade.call_args_list[0].args[2], flat.call_args_list[0].args[2])
        self.assertEqual(result["trade_radar_results"]["Signal"].tolist(), ["BUY", "BUY"])
        self.assertEqual(result["trade_radar_results"]["Live CMP"].tolist(), [101.0, 202.0])
        self.assertEqual(result["flat_base_scan_summary"]["no_setup"], 2)

    @patch("combined_scanner.time.sleep")
    @patch("combined_scanner.get_live_prices", return_value={})
    @patch("combined_scanner.build_ranked_watchlists")
    @patch("combined_scanner.build_momentum_ranking", return_value=pd.DataFrame())
    @patch("combined_scanner.completed_daily_data", return_value=pd.DataFrame())
    @patch("combined_scanner.scan_flat_base_stock", return_value=(pd.DataFrame(), "No qualifying base"))
    @patch("combined_scanner.scan_trade_radar_stock", return_value={"Stock": "AAA", "Signal": "BUY", "Rank Score": 90})
    @patch("combined_scanner.get_historical_data", side_effect=RuntimeError("history unavailable"))
    @patch("combined_scanner.get_instrument_token", return_value=100)
    @patch("combined_scanner.get_long_term_stocks", return_value=["AAA"])
    @patch("combined_scanner.get_nifty200_stocks", return_value=["AAA"])
    def test_history_failure_is_reported_for_each_applicable_engine(
        self, long_term_universe, universe, token, history, trade, flat, completed, momentum_rank,
        flat_rank, live_prices, sleep
    ):
        result = combined_scanner.run_all_scanners(FakeKite())
        self.assertEqual(len(result["trade_radar_errors"]), 1)
        self.assertEqual(len(result["flat_base_errors"]), 1)
        self.assertEqual(result["trade_radar_results"].iloc[0]["Signal"], "ERROR")


    @patch("combined_scanner.time.sleep")
    @patch("combined_scanner.get_live_prices", return_value={})
    @patch("combined_scanner.build_ranked_watchlists")
    @patch("combined_scanner.build_momentum_ranking", return_value=pd.DataFrame())
    @patch("combined_scanner.calculate_stock_metrics")
    @patch("combined_scanner.completed_daily_data", return_value=pd.DataFrame())
    @patch("combined_scanner.scan_flat_base_stock", return_value=(pd.DataFrame(), "No usable daily candles"))
    @patch("combined_scanner.scan_trade_radar_stock", return_value={"Stock": "AAA", "Signal": "BUY", "Rank Score": 90})
    @patch("combined_scanner.get_historical_data", return_value=[{"date": pd.Timestamp("2026-12-10")}])
    @patch("combined_scanner.get_instrument_token", return_value=100)
    @patch("combined_scanner.get_long_term_stocks", return_value=["AAA"])
    @patch("combined_scanner.get_nifty200_stocks", return_value=["AAA"])
    def test_unusable_flat_base_data_is_counted_as_error_not_no_setup(
        self, long_term_universe, universe, token, history, trade, flat, completed, metrics,
        momentum_rank, flat_rank, live_prices, sleep
    ):
        flat_rank.return_value = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
        result = combined_scanner.run_all_scanners(FakeKite())
        self.assertEqual(result["flat_base_scan_summary"]["no_setup"], 0)
        self.assertEqual(result["flat_base_scan_summary"]["errors"], 1)
        self.assertEqual(result["flat_base_errors"].iloc[0]["Error"], "No usable daily candles")

    @patch("combined_scanner.time.sleep")
    @patch("combined_scanner.get_live_prices", return_value={})
    @patch("combined_scanner.build_ranked_watchlists")
    @patch("combined_scanner.build_momentum_ranking", return_value=pd.DataFrame())
    @patch("combined_scanner.calculate_stock_metrics")
    @patch("combined_scanner.completed_daily_data", return_value=pd.DataFrame())
    @patch("combined_scanner.scan_flat_base_stock", return_value=(pd.DataFrame(), "No qualifying base"))
    @patch("combined_scanner.scan_trade_radar_stock", return_value={"Stock": "AAA", "Signal": "BUY", "Rank Score": 90})
    @patch("combined_scanner.get_historical_data", return_value=[{"date": pd.Timestamp("2026-12-10")}])
    @patch("combined_scanner.get_instrument_token", return_value=100)
    @patch("combined_scanner.get_long_term_stocks", return_value=["AAA"])
    @patch("combined_scanner.get_nifty200_stocks", return_value=["AAA"])
    def test_fno_master_failure_does_not_silently_run_momentum(
        self, long_term_universe, universe, token, history, trade, flat, completed, metrics,
        momentum_rank, flat_rank, live_prices, sleep
    ):
        class BrokenFnoKite:
            def instruments(self, exchange):
                raise RuntimeError("NFO unavailable")
        flat_rank.return_value = (pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
        result = combined_scanner.run_all_scanners(BrokenFnoKite())
        metrics.assert_not_called()
        self.assertEqual(len(result["momentum_errors"]), 1)
        self.assertIn("F&O eligibility unavailable", result["momentum_errors"].iloc[0]["Error"])


if __name__ == "__main__":
    unittest.main()
