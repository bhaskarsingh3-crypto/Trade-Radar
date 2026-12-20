"""Shared in-process cache for completed scanner snapshots across Streamlit pages.

The market scan output is common research data, not user holdings or credentials.
The cache survives page navigation and separate Streamlit WebSocket sessions while
the app process remains alive. A server restart clears it and requires a new scan.
"""
import streamlit as st


@st.cache_resource
def _shared_scan_store():
    return {}


def publish_scan_results(results):
    """Publish a completed scanner snapshot for all pages in this app process."""
    if not isinstance(results, dict):
        raise TypeError("Scanner results must be provided as a dictionary.")
    _shared_scan_store().update(results)


def hydrate_scan_results():
    """Load the latest shared scanner snapshot into the current page session."""
    for key, value in _shared_scan_store().items():
        st.session_state[key] = value
