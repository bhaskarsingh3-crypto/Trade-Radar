from streamlit.testing.v1 import AppTest


def test_momentum_monitor_page_loads_without_credentials_or_network():
    app = AppTest.from_file("pages/3_Momentum_Monitor.py", default_timeout=20).run()

    assert not app.exception, "\n".join(
        str(error.message) for error in app.exception
    )
    assert any(
        "Nifty 200 Momentum Monitor" in str(element.value)
        for element in app.title
    )

def test_momentum_groups_are_capped_and_mutually_exclusive():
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
    namespace = {"pd": pd, "np": np, "TOP_LEADERS": 30}
    exec(compile(module, "momentum_monitor", "exec"), namespace)
    build = namespace["build_momentum_ranking"]

    rows = []
    # 3 ready, 3 near, 3 strongest, then 3 weakening.
    for i in range(12):
        healthy = i < 9
        rows.append({
            "Symbol": f"S{i:02d}",
            "Risk Adj 6M": 12 - i,
            "Risk Adj 12M": 12 - i,
            "12M Return %": 20 - i,
            "Absolute Strength": True,
            "Trend Confirmed": healthy,
            "Breakout Confirmed": i < 3,
            "Near Entry Setup": 3 <= i < 6,
            "Two Closes Below 50 DMA": not healthy,
            "50 DMA": 100 if healthy else 90,
            "200 DMA": 95,
            "Rising 50 DMA": healthy,
        })

    result = build(rows)
    counts = result["Status"].value_counts().to_dict()
    assert counts.get("READY TO BUY", 0) == 3
    assert counts.get("NEAR BUY", 0) == 3
    assert counts.get("STRONGEST MOMENTUM", 0) == 3
    assert counts.get("TREND WEAKENING", 0) == 3
    displayed = result[result["Status"] != "NOT DISPLAYED"]
    assert displayed["Symbol"].is_unique
    assert displayed.groupby("Status").size().max() <= 3

if __name__ == "__main__":
    test_momentum_monitor_page_loads_without_credentials_or_network()
    test_momentum_groups_are_capped_and_mutually_exclusive()
