
import pandas as pd
from pathlib import Path

from zerodha_data import connect_zerodha, get_historical_data
from instruments import get_instrument_token
from universe import get_nifty200_stocks

from pattern_backtest import (
    backtest_vcp,
    vcp_performance_report
)
# Backtest settings
HISTORY_DAYS = 1095  # Approximately 3 years
HOLDING_PERIODS = (3, 5, 10)

# Initial transaction-cost assumptions
ROUND_TRIP_COSTS = (0.15, 0.25, 0.35)

OUTPUT_DIR = Path("vcp_backtest_results")
OUTPUT_DIR.mkdir(exist_ok=True)

def main():

    print("\nStarting Nifty 200 VCP Backtest...")

    kite, profile = connect_zerodha()

    if kite is None:
        print("ERROR: Zerodha connection failed.")
        return

    print("Zerodha connected successfully.")
