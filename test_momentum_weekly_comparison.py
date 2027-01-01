import unittest
import numpy as np
import pandas as pd
from momentum_weekly_comparison import backtest_weekly

class WeeklyResearchTest(unittest.TestCase):
    def sample(self):
        dates=pd.bdate_range("2018-01-01","2025-12-31")
        frames=[]
        for symbol,k in [("A",.0002),("B",.0003),("C",.0004)]:
            px=100*np.exp(k*np.arange(len(dates)))
            frames.append(pd.DataFrame({"date":dates,"symbol":symbol,"open":px,"close":px}))
        return pd.concat(frames,ignore_index=True)

    def test_weekly_and_hybrid_run(self):
        d=self.sample()
        for hybrid in (False,True):
            equity,trades,picks=backtest_weekly(d,hybrid=hybrid)
            self.assertFalse(equity.empty)
            self.assertTrue(np.isfinite(equity.equity).all())
            self.assertTrue((picks.groupby("date").size()<=2).all())

if __name__=="__main__": unittest.main()
