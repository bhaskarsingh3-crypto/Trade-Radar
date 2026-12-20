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
