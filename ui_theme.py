import streamlit as st


def apply_dashboard_theme():
    """Shared visual system for Trade Radar, Flat Base and Momentum pages."""
    st.markdown(
        """
        <style>
        :root {
            --app-bg: #F4F7FB;
            --surface: #FFFFFF;
            --ink: #172B4D;
            --muted: #66768C;
            --line: #E1E8F0;
            --navy: #183B63;
            --blue: #2563EB;
            --teal: #0F8B78;
        }

        .stApp { background: var(--app-bg); color: var(--ink); }
        [data-testid="stHeader"] { background: rgba(244,247,251,.92); }
        [data-testid="stSidebar"] { background: #EDF2F8; }
        .block-container { max-width: 1440px; padding-top: 1.65rem; padding-bottom: 3rem; }

        h1, h2, h3, h4 { color: var(--navy) !important; letter-spacing: -0.025em; }
        h1 { font-size: clamp(1.65rem, 3vw, 2.25rem) !important; font-weight: 750 !important; }
        h2 { font-size: 1.35rem !important; font-weight: 700 !important; }
        h3 { font-size: 1.08rem !important; font-weight: 680 !important; }
        p, label, .stMarkdown, [data-testid="stWidgetLabel"] { color: #344861; }
        [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }

        [data-testid="stMetric"] {
            background: var(--surface); border: 1px solid var(--line);
            border-radius: 14px; padding: 13px 15px; box-shadow: 0 2px 8px rgba(24,59,99,.035);
        }
        [data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: .78rem !important; }
        [data-testid="stMetricValue"] { color: var(--navy) !important; font-weight: 750 !important; }

        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stExpander"] {
            background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
        }
        [data-testid="stExpander"] summary { font-weight: 650; color: var(--navy); }
        .stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--line); }
        .stTabs [data-baseweb="tab"] {
            height: 42px; padding: 0 15px; color: var(--muted);
            border-radius: 9px 9px 0 0; font-weight: 650;
        }
        .stTabs [aria-selected="true"] { color: var(--blue) !important; }

        .stButton button, .stLinkButton a {
            border-radius: 10px; min-height: 2.65rem; font-weight: 650;
            border: 1px solid #D6E1EE;
        }
        .stButton button[kind="primary"] {
            background: var(--blue); border-color: var(--blue); color: #FFFFFF !important;
            box-shadow: 0 3px 8px rgba(37,99,235,.15);
        }
        .stButton button[kind="primary"]:hover { background: #1D4ED8; border-color: #1D4ED8; }
        [data-testid="stDataFrame"] {
            background: var(--surface); border: 1px solid var(--line);
            border-radius: 12px; overflow: hidden;
        }
        [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {
            background: #FFFFFF; color: var(--ink) !important; border-radius: 9px;
        }
        [data-testid="stProgressBar"] > div > div { background: var(--teal); }
        hr { border-color: var(--line); }

        @media (max-width: 700px) {
            .block-container { padding: 1rem .8rem 2rem .8rem; }
            h1 { font-size: 1.55rem !important; }
            h2 { font-size: 1.18rem !important; }
            [data-testid="stMetric"] { padding: 10px; }
            [data-testid="stMetricValue"] { font-size: 1.25rem !important; }
            .stTabs [data-baseweb="tab"] { padding: 0 10px; font-size: .78rem; }
            [data-testid="stDataFrame"] { font-size: .82rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
