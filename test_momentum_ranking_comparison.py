import unittest
import numpy as np
import pandas as pd
from momentum_ranking_comparison import prepare, features, run, WEIGHTS

class ResearchTest(unittest.TestCase):
    def sample(self):
        dates=pd.bdate_range("2019-01-01","2023-12-29")
        return pd.concat([pd.DataFrame({"date":dates,"symbol":s,
            "open":100*np.exp(k*np.arange(len(dates))),
            "close":100*np.exp(k*np.arange(len(dates)))}) for s,k in
            [("A",.0002),("B",.0004),("C",.0006)]])

    def test_weights(self):
        self.assertTrue(all(abs(sum(w.values())-1)<1e-10 for w in WEIGHTS.values()))

    def test_duplicate_fails(self):
        d=self.sample()
        with self.assertRaises(ValueError):
            prepare(pd.concat([d,d.iloc[:1]]))

    def test_output(self):
        eq,tr,sel,ranks=run(self.sample())
        self.assertEqual(set(eq.strategy),set(WEIGHTS))
        self.assertTrue(np.isfinite(eq.equity).all())
        self.assertFalse(ranks.empty)
        self.assertTrue((sel.groupby(["strategy","date"]).size()<=2).all())

    def test_no_future_change_to_past_ranks(self):
        d=self.sample()
        _,_,_,a=run(d)
        d.loc[d.date>="2023-07-01",["open","close"]]*=2
        _,_,_,b=run(d)
        cols=["strategy","period","symbol","rank"]
        pd.testing.assert_frame_equal(
            a[a.period<pd.Period("2023-07")][cols].reset_index(drop=True),
            b[b.period<pd.Period("2023-07")][cols].reset_index(drop=True))

if __name__=="__main__": unittest.main()
