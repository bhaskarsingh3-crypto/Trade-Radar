import pandas as pd

from swing_positional_engine import build_swing_positional_shortlist


def test_filters_other_signals_and_consolidates_duplicates_without_blending_plans():
    trade = pd.DataFrame([
        {"Stock": "AAA", "Signal": "BUY", "Price": 100, "Entry Trigger": 101,
         "Stop-Loss": 95, "Dynamic T1": 112, "Dynamic T2": 120, "Rank Score": 80},
        {"Stock": "BBB", "Signal": "WAIT", "Price": 50},
        {"Stock": "CCC", "Signal": "STRONG WATCH", "Price": 70},
    ])
    swing = pd.DataFrame([
        {"Symbol": "AAA", "Action": "STRONG WATCH", "Daily Close": 100,
         "Entry Price": 102, "Stop Loss": 96, "T1 Target": 110,
         "T2 Target": 118, "Reward Risk Ratio": 2.0, "Setup Score": 75},
        {"Symbol": "DDD", "Action": "HIDDEN", "Daily Close": 30},
    ])
    positional = pd.DataFrame([
        {"Symbol": "EEE", "Action": "BUY", "Daily Close": 200,
         "Entry Price": 201, "Stop Loss": 190, "T1 Target": 220,
         "T2 Target": 240, "Reward Risk Ratio": 1.7, "Setup Score": 88},
    ])

    buys, watches = build_swing_positional_shortlist(trade, swing, positional)

    assert [row["Symbol"] for row in buys] == ["AAA", "EEE"]
    assert [row["Symbol"] for row in watches] == ["CCC"]
    aaa = buys[0]
    assert aaa["Signal"] == "BUY"  # A genuine Trade Radar BUY remains BUY.
    assert "Trade Radar" in aaa["Qualifying Strategy / Strategies"]
    assert "Flat Base (Swing)" in aaa["Qualifying Strategy / Strategies"]
    assert len(aaa["_plans"]) == 2
    assert {plan["Signal"] for plan in aaa["_plans"]} == {"BUY", "STRONG WATCH"}
    assert aaa["Entry"] == 101  # The primary BUY plan is not blended with Flat Base.
    assert "BBB" not in {row["Symbol"] for row in buys + watches}
    assert "DDD" not in {row["Symbol"] for row in buys + watches}


def test_empty_inputs_return_empty_lists():
    buys, watches = build_swing_positional_shortlist(None, pd.DataFrame(), None)
    assert buys == []
    assert watches == []
