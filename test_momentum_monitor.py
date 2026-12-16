from streamlit.testing.v1 import AppTest


def test_momentum_monitor_page_loads_without_credentials_or_network():
    app = AppTest.from_file("pages/3_Momentum_Monitor.py", default_timeout=20).run()

    assert not app.exception, "\n".join(
        str(error.message) for error in app.exception
    )
    assert any(
        "Momentum Monitor" in str(element.value)
        for element in app.title
    )


def _load_ranking_function():
    import ast
    import numpy as np
    import pandas as pd
    from pathlib import Path

    source = Path("pages/3_Momentum_Monitor.py").read_text()
    tree = ast.parse(source)
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "build_momentum_ranking"
    )
    module = ast.Module(body=[function], type_ignores=[])
    namespace = {
        "pd": pd,
        "np": np,
        "TOP_LEADERS": 30,
        "MAX_ENTRY_EXTENSION_PCT": 10.0,
    }
    exec(compile(module, "momentum_monitor", "exec"), namespace)
    return namespace["build_momentum_ranking"]


def test_momentum_buy_limit_and_ema20_entry_guard():
    build = _load_ranking_function()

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

    result = build(rows)
    counts = result["Status"].value_counts().to_dict()

    # The top two qualified leaders remain BUY even when more than 10% above EMA20.
    # Extension is an informational warning, not a hard eligibility filter.
    assert counts.get("BUY", 0) == 2
    assert counts.get("RISING LEADER", 0) == 7
    assert counts.get("NOT DISPLAYED", 0) == 3
    assert result.loc[result["Symbol"] == "S00", "Status"].iloc[0] == "BUY"
    assert result.loc[result["Symbol"] == "S01", "Status"].iloc[0] == "BUY"
    assert result.loc[result["Symbol"] == "S01", "Entry Risk"].iloc[0] == "EXTENDED - WAIT"
    assert result.loc[result["Symbol"] == "S02", "Status"].iloc[0] == "RISING LEADER"
    assert result["Symbol"].is_unique


if __name__ == "__main__":
    test_momentum_monitor_page_loads_without_credentials_or_network()
    test_momentum_buy_limit_and_ema20_entry_guard()



def test_holdings_review_compares_weekly_rank_and_momentum_score():
    import ast
    import numpy as np
    import pandas as pd
    from pathlib import Path

    source = Path("pages/3_Momentum_Monitor.py").read_text()
    tree = ast.parse(source)
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "build_momentum_holding_status"
    )
    module = ast.Module(body=[function], type_ignores=[])
    namespace = {"pd": pd, "np": np, "TOP_LEADERS": 30}
    exec(compile(module, "momentum_monitor", "exec"), namespace)
    build = namespace["build_momentum_holding_status"]

    closes = np.linspace(100, 180, 230)
    daily = pd.DataFrame({"close": closes})
    holdings = pd.DataFrame([{
        "Symbol": "LAURUSLABS",
        "Entry Price": 160.0,
        "Previous Rank": 35,
        "Previous Momentum Score": 1.10,
    }])
    ranked = pd.DataFrame([{
        "Symbol": "LAURUSLABS",
        "Rank": 20,
        "Momentum Score": 1.50,
        "6M Return %": 35.0,
        "12M Return %": 60.0,
        "20 EMA Distance %": 8.0,
        "RSI 14": 68.0,
        "Runner Trend": "ABOVE SUPERTREND",
    }])

    result = build(holdings, {"LAURUSLABS": daily}, ranked)
    row = result.iloc[0]
    assert row["Action"] == "HOLD"
    assert row["Rank Change"] == 15
    assert round(row["Score Change"], 2) == 0.40
    assert row["Runner Trend"] == "ABOVE SUPERTREND"
