"""Browser-local persistence for scanner result snapshots, never credentials or raw account data."""
import json
from io import StringIO
from pathlib import Path
import time

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

_snapshot = components.declare_component(
    "trade_radar_snapshot",
    path=str(Path(__file__).resolve().parent / "snapshot_component"),
)

KEYS = {
    "scan_time", "stocks_count", "lt_universe", "fno_count",
    "momentum_results", "momentum_errors", "live_prices", "live_price_error",
    "momentum_scan_time", "lt_signals", "lt_errors", "lt_scan_count",
    "lt_scan_time", "lt_entry_mode", "combined_scan_complete",
    "short_term_signals", "short_term_errors", "short_term_breadth",
}

def _pack(value):
    if isinstance(value, pd.DataFrame):
        return {"frame": json.loads(value.to_json(orient="split", date_format="iso"))}
    if isinstance(value, (dict, list, str, int, float, bool)) or value is None:
        return value
    return str(value)

def _unpack(value):
    if isinstance(value, dict) and set(value) == {"frame"}:
        return pd.read_json(StringIO(json.dumps(value["frame"])), orient="split")
    return value

def publish_scan_results(results):
    if not isinstance(results, dict):
        raise TypeError("Scanner results must be provided as a dictionary.")
    st.session_state.update(results)
    payload = {key: _pack(st.session_state[key]) for key in KEYS if key in st.session_state}
    saved_at = time.time_ns()
    st.session_state["_scan_snapshot_saved_at"] = saved_at
    st.session_state["_scan_snapshot_out"] = json.dumps({"version": 1, "saved_at": saved_at, "results": payload}, allow_nan=False)

def hydrate_scan_results():
    incoming = _snapshot(snapshot=st.session_state.get("_scan_snapshot_out", ""), key="trade_radar_browser_snapshot", default="")
    if not incoming:
        return
    try:
        envelope = json.loads(incoming)
        if envelope.get("version") != 1 or envelope.get("saved_at", 0) <= st.session_state.get("_scan_snapshot_saved_at", 0):
            return
        restored = {key: _unpack(value) for key, value in envelope["results"].items() if key in KEYS}
        st.session_state.update(restored)
        st.session_state["_scan_snapshot_saved_at"] = envelope["saved_at"]
        st.session_state["_scan_snapshot_out"] = incoming
    except (ValueError, TypeError, KeyError):
        return
