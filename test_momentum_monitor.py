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
