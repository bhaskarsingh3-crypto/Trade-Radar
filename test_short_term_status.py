import unittest
from datetime import datetime
from zoneinfo import ZoneInfo
from short_term_engine import display_status

IST = ZoneInfo("Asia/Kolkata")

class ShortTermStatusTests(unittest.TestCase):
    def now(self, day, hour, minute=0):
        return datetime(2026, 12, day, hour, minute, tzinfo=IST)

    def test_unconfirmed_entry_waits(self):
        self.assertEqual(display_status({"Signal date":"2026-12-29","Entry date":None}, self.now(30, 10)), "WAIT")

    def test_confirmed_open_is_candidate_only_during_session(self):
        row = {"Signal date":"2026-12-29","Entry date":"2026-12-30"}
        self.assertEqual(display_status(row, self.now(30, 10)), "BUY CANDIDATE")
        self.assertEqual(display_status(row, self.now(30, 15, 30)), "EXPIRED")
        self.assertEqual(display_status(row, self.now(31, 10)), "EXPIRED")

    def test_after_close_unconfirmed_prior_signal_expires(self):
        self.assertEqual(display_status({"Signal date":"2026-12-29","Entry date":None}, self.now(30, 19)), "EXPIRED")

if __name__ == "__main__":
    unittest.main()
