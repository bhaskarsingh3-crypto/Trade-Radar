import unittest

import pandas as pd

from short_term_strategy import calculate_nifty500_breadth, build_short_term_results, diagnose_short_term_filters


def rising_candles():
    dates = pd.bdate_range("2025-01-01", periods=230)
    close = [100.0 + i * 0.25 for i in range(len(dates))]
    return [
        {
            "date": date.to_pydatetime(),
            "open": price - 0.1,
            "high": price + 0.5,
            "low": price - 0.5,
            "close": price,
            "volume": 100000,
        }
        for date, price in zip(dates, close)
    ]


class ShortTermStrategyTests(unittest.TestCase):
    def test_breadth_uses_valid_same_session_ema200_constituents(self):
        candles = rising_candles()
        history = {f"STOCK{i}": candles for i in range(450)}
        breadth = calculate_nifty500_breadth(history, expected_count=500)
        self.assertTrue(breadth["valid"])
        self.assertEqual(breadth["eligible_count"], 450)
        self.assertEqual(breadth["breadth_pct"], 100.0)

    def test_breadth_fails_closed_below_90_percent_coverage(self):
        candles = rising_candles()
        history = {f"STOCK{i}": candles for i in range(449)}
        breadth = calculate_nifty500_breadth(history, expected_count=500)
        self.assertFalse(breadth["valid"])
        self.assertIsNone(breadth["breadth_pct"])
        self.assertIn("coverage is only 449/500", breadth["error"])

    def test_below_60_percent_breadth_blocks_all_new_entries(self):
        breadth = {"valid": True, "breadth_pct": 59.99, "date": "2026-12-30"}
        rows, errors = build_short_term_results({}, breadth)
        self.assertEqual(rows, [])
        self.assertEqual(errors, [])

    def test_diagnostics_report_history_funnel(self):
        diagnostics = diagnose_short_term_filters({}, {"valid": True, "breadth_pct": 70.0})
        self.assertEqual(diagnostics["Downloaded symbols"], 0)
        self.assertEqual(diagnostics["Final qualifying signals"], 0)

    def test_missing_breadth_blocks_entries_with_clear_error(self):
        rows, errors = build_short_term_results({}, None)
        self.assertEqual(rows, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("Market breadth unavailable", errors[0]["Error"])


if __name__ == "__main__":
    unittest.main()
