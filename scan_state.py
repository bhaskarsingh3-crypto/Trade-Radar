"""Session-scoped scanner snapshot shared by Streamlit multipage navigation.

Streamlit session_state persists while a user navigates between pages in the
same session. Do not use a process-global cache here: it can leak one user's
market snapshot into another user's session.
"""
import streamlit as st


def publish_scan_results(results):
    """Publish a completed scanner snapshot into the current user session."""
    if not isinstance(results, dict):
        raise TypeError("Scanner results must be provided as a dictionary.")
    st.session_state.update(results)


def hydrate_scan_results():
    """Compatibility no-op: page navigation already retains session_state."""
    return None
