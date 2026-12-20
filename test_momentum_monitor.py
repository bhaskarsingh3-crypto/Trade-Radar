from streamlit.testing.v1 import AppTest

from momentum_engine import build_momentum_ranking


def test_momentum_monitor_page_loads_without_credentials_or_network():
    app = AppTest.from_file("pages/3_Momentum_Monitor.py", default_timeout=20).run()

    assert not app.exception, "\\n".join(
        str(error.message) for error in app.exception
    )
    assert any(
        "Momentum Monitor" in str(element.value)
        for element in app.title
    )


def test_momentum_buy_limit_and_ema20_entry_guard():
    rows = []
    for i in range(12):
        healthy = i < 9
        rows.append({
            "Symbol": f"S{i:02d}",
            "Risk Adj 6M": 12 - i,
            "Risk Adj 12M": 12 - i,
            "12M Return %": 20 - i,
            "Absolute Strength": True,
            "Trend Confirmed": healthy,
            "20 EMA Distance %": 10.0 if i == 0 else (10.01 if i == 1 else 5.0),
        })

    result = build_momentum_ranking(rows)
    counts = result["Status"].value_counts().to_dict()

    # Preserve the established limit and inclusive 10% EMA20 boundary.
    assert counts.get("BUY", 0) == 2
    assert counts.get("RISING LEADER", 0) == 7
    assert counts.get("NOT DISPLAYED", 0) == 3
    assert result.loc[result["Symbol"] == "S00", "Status"].iloc[0] == "BUY"
    assert result.loc[result["Symbol"] == "S01", "Status"].iloc[0] == "RISING LEADER"
    assert result.loc[result["Symbol"] == "S02", "Status"].iloc[0] == "BUY"
    assert result["Symbol"].is_unique


if __name__ == "__main__":
    test_momentum_monitor_page_loads_without_credentials_or_network()
    test_momentum_buy_limit_and_ema20_entry_guard()

def _load_holding_status_function():
    """Load the page's real holding-status function without running Streamlit UI."""
    import ast
    from pathlib import Path
    import numpy as np
    import pandas as pd

    page_path = Path(__file__).parent / "pages" / "3_Momentum_Monitor.py"
    tree = ast.parse(page_path.read_text(encoding="utf-8"))
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "build_momentum_holding_status"
    )
    module = ast.Module(body=[function], type_ignores=[])
    namespace = {"pd": pd, "np": np, "TOP_LEADERS": 30}
    exec(compile(module, str(page_path), "exec"), namespace)
    return namespace[function.name]


def test_holding_status_requires_200_dma_break_for_sell_and_holds_leaders():
    import numpy as np
    import pandas as pd

    assess = _load_holding_status_function()
    holdings = pd.DataFrame([
        {"Symbol": "LEADER", "Entry Price": 150.0},
        {"Symbol": "OUTSIDE_TOP30", "Entry Price": 150.0},
        {"Symbol": "BELOW_200DMA", "Entry Price": 150.0},
        {"Symbol": "NO_HISTORY", "Entry Price": 150.0},
    ])

    rising = pd.DataFrame({"close": np.linspace(100.0, 220.0, 220)})
    two_closes_below_50 = rising.copy()
    two_closes_below_50.loc[218, "close"] = 180.0
    two_closes_below_50.loc[219, "close"] = 179.0
    below_200 = rising.copy()
    below_200.loc[219, "close"] = 100.0

    result = assess(
        holdings,
        {
            "LEADER": rising,
            "OUTSIDE_TOP30": rising,
            "BELOW_200DMA": below_200,
            "NO_HISTORY": rising.tail(100),
        },
        pd.DataFrame([
            {"Symbol": "LEADER", "Rank": 1},
            {"Symbol": "OUTSIDE_TOP30", "Rank": 31},
            {"Symbol": "BELOW_200DMA", "Rank": 2},
        ]),
    ).set_index("Symbol")

    assert result.loc["LEADER", "Action"] == "HOLD"
    assert result.loc["OUTSIDE_TOP30", "Action"] == "REVIEW"
    assert result.loc["BELOW_200DMA", "Action"] == "SELL"
    assert result.loc["NO_HISTORY", "Action"] == "DATA NEEDED"


def test_two_closes_below_50_dma_trigger_review_not_sell():
    import numpy as np
    import pandas as pd

    assess = _load_holding_status_function()
    daily = pd.DataFrame({"close": np.linspace(100.0, 220.0, 220)})
    daily.loc[218, "close"] = 180.0
    daily.loc[219, "close"] = 179.0

    result = assess(
        pd.DataFrame([{"Symbol": "PULLBACK", "Entry Price": 150.0}]),
        {"PULLBACK": daily},
        pd.DataFrame([{"Symbol": "PULLBACK", "Rank": 5}]),
    )

    assert result.iloc[0]["Action"] == "REVIEW"
    assert "Two closes below the 50 DMA" in result.iloc[0]["Reason"]

