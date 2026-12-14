import unittest
import numpy as np
import pandas as pd

from short_term_tightening import prepare_data, detect_short_term_tightening


class TestShortTermTightening(unittest.TestCase):
    def sample(self, rows=100):
        close = np.linspace(80, 120, rows)
        return pd.DataFrame({
            "Date": pd.date_range("2025-01-01", periods=rows, freq="B"),
            "Open": close - 0.2,
            "High": close + 0.8,
            "Low": close - 0.8,
            "Close": close,
            "Volume": np.full(rows, 100000),
        })

    def test_rejects_short_history(self):
        self.assertIsNone(prepare_data(self.sample(40)))

    def test_rejects_missing_volume(self):
        df = self.sample().drop(columns=["Volume"])
        self.assertIsNone(prepare_data(df))

    def test_returns_none_when_no_tightening(self):
        self.assertIsNone(detect_short_term_tightening(self.sample()))

    def test_candidate_has_expected_fields(self):
        df = self.sample()
        # Create a strong rising trend followed by a tight 15-session shelf.
        base = float(df["Close"].iloc[-16])
        for i in range(len(df) - 15, len(df)):
            offset = i - (len(df) - 15)
            c = base + 7.5 + 0.05 * offset
            df.loc[i, ["Open", "High", "Low", "Close"]] = [
                c - 0.05, c + 0.15, c - 0.15, c
            ]
            df.loc[i, "Volume"] = 60000
        result = detect_short_term_tightening(df)
        self.assertIsNotNone(result)
        self.assertIn(result["Status"], [
            "STRONG WATCH - TIGHTENING",
            "BUY CANDIDATE - BREAKOUT CONFIRMED",
        ])
        self.assertIn("Pivot", result)
        self.assertIn("Width Contraction %", result)


if __name__ == "__main__":
    unittest.main()
