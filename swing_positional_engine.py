"""Presentation-only consolidation for Trade Radar and Flat Base results.

This module never recalculates strategy signals or combines strategy scores.
"""
import pandas as pd


def _frame(value):
    return value.copy() if isinstance(value, pd.DataFrame) else pd.DataFrame()


def _value(row, key, fallback=None):
    value = row.get(key, fallback)
    try:
        return value if pd.notna(value) else fallback
    except (TypeError, ValueError):
        return fallback


def build_swing_positional_shortlist(trade_radar, flat_swing, flat_positional):
    """Return BUY/STRONG WATCH rows, consolidated by symbol with separate plans."""
    candidates = []

    trade = _frame(trade_radar)
    if not trade.empty and "Signal" in trade.columns:
        trade = trade[trade["Signal"].astype(str).str.upper().isin(["BUY", "STRONG WATCH"])]
        for _, row in trade.iterrows():
            candidates.append({
                "Symbol": str(_value(row, "Stock", "")).strip().upper(),
                "Signal": str(_value(row, "Signal", "")).upper(),
                "Strategy": "Trade Radar",
                "Horizon": "Swing / Positional",
                "CMP": _value(row, "Live CMP", _value(row, "Price")),
                "Entry": _value(row, "Entry Trigger"),
                "Stop": _value(row, "Stop-Loss"),
                "T1": _value(row, "Dynamic T1"),
                "T1 RR": _value(row, "T1 Reward/Risk"),
                "T2": _value(row, "Dynamic T2"),
                "T2 RR": _value(row, "T2 Reward/Risk"),
                "Score": _value(row, "Rank Score"),
                "Setup": _value(row, "Setup Type", _value(row, "Entry Readiness", "")),
            })

    for frame_value, horizon in [(flat_swing, "Swing"), (flat_positional, "Positional")]:
        frame = _frame(frame_value)
        if frame.empty or "Action" not in frame.columns:
            continue
        frame = frame[frame["Action"].astype(str).str.upper().isin(["BUY", "STRONG WATCH"])]
        for _, row in frame.iterrows():
            candidates.append({
                "Symbol": str(_value(row, "Symbol", "")).strip().upper(),
                "Signal": str(_value(row, "Action", "")).upper(),
                "Strategy": "Flat Base",
                "Horizon": horizon,
                "CMP": _value(row, "Daily Close"),
                "Entry": _value(row, "Entry Price"),
                "Stop": _value(row, "Stop Loss"),
                "T1": _value(row, "T1 Target", _value(row, "T1")),
                "T1 RR": _value(row, "Reward Risk Ratio", _value(row, "T1 RR")),
                "T2": _value(row, "T2 Target", _value(row, "T2")),
                "T2 RR": _value(row, "T2 Reward Risk Ratio", _value(row, "T2 RR")),
                "Score": _value(row, "Setup Score"),
                "Setup": _value(row, "Reason", _value(row, "Action Reason", "")),
            })

    by_symbol = {}
    for item in candidates:
        if item["Symbol"]:
            by_symbol.setdefault(item["Symbol"], []).append(item)

    consolidated = []
    for symbol, plans in by_symbol.items():
        signal = "BUY" if any(plan["Signal"] == "BUY" for plan in plans) else "STRONG WATCH"
        primary = next((plan for plan in plans if plan["Signal"] == signal), plans[0])
        strategies = sorted({f'{plan["Strategy"]} ({plan["Horizon"]})' for plan in plans})
        consolidated.append({
            "Symbol": symbol,
            "Signal": signal,
            "Qualifying Strategy / Strategies": " + ".join(strategies),
            "Plan Source": f'{primary["Strategy"]} · {primary["Horizon"]}',
            "CMP": primary["CMP"],
            "Entry": primary["Entry"],
            "Stop Loss": primary["Stop"],
            "T1": primary["T1"],
            "T1 RR": primary["T1 RR"],
            "T2": primary["T2"],
            "T2 RR": primary["T2 RR"],
            "_plans": plans,
        })

    buys = [row for row in consolidated if row["Signal"] == "BUY"]
    watches = [row for row in consolidated if row["Signal"] == "STRONG WATCH"]
    return buys, watches
