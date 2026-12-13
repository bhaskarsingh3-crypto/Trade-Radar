import streamlit as st


def apply_dashboard_theme():
    """Shared visual system for Trade Radar, Flat Base and Momentum Monitor."""
    st.markdown(
        """
        <style>
        :root {
            --app-bg: #F4F7FB;
            --surface: #FFFFFF;
            --surface-soft: #F8FAFD;
            --ink: #172B4D;
            --muted: #64748B;
            --line: #DFE7F1;
            --brand: #2457C5;
            --brand-hover: #1947A8;
            --positive: #087F68;
        }

        .stApp { background: var(--app-bg); color: var(--ink); }
        [data-testid="stHeader"] { background: rgba(244,247,251,.94); }
        [data-testid="stMainBlockContainer"] {
            max-width: 1440px;
            padding-top: 1.7rem;
            padding-bottom: 3rem;
        }
        [data-testid="stSidebar"] { background: #EDF2F8; }
        h1, h2, h3, h4 { color: var(--ink) !important; letter-spacing: -.025em; }
        h1 { font-size: clamp(1.65rem, 3vw, 2.25rem) !important; font-weight: 750 !important; }
        h2 { font-size: clamp(1.25rem, 2.2vw, 1.55rem) !important; font-weight: 700 !important; }
        h3 { font-size: 1.08rem !important; font-weight: 680 !important; }
        p, label, .stMarkdown, [data-testid="stWidgetLabel"] { color: #334A68; }
        [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }

        [data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 15px;
            padding: 15px 17px;
            box-shadow: 0 2px 8px rgba(24,49,83,.035);
        }
        [data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: .82rem; }
        [data-testid="stMetricValue"] { color: var(--ink) !important; font-weight: 750; }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 15px;
        }
        [data-testid="stExpander"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 13px;
        }
        [data-testid="stAlert"] { border-radius: 12px; }
        [data-testid="stTabs"] [data-baseweb="tab-list"] {
            gap: 7px;
            border-bottom: 1px solid var(--line);
        }
        [data-testid="stTabs"] button[role="tab"] {
            border-radius: 9px 9px 0 0;
            padding: .55rem .9rem;
            font-weight: 650;
        }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border: 1px solid var(--line);
            border-radius: 12px;
            overflow: hidden;
            background: var(--surface);
        }
        .stButton button, [data-testid="stLinkButton"] a {
            border-radius: 10px;
            font-weight: 650;
            min-height: 2.65rem;
            transition: background .15s ease, border-color .15s ease;
        }
        .stButton button[kind="primary"] {
            background: var(--brand);
            border-color: var(--brand);
            color: white !important;
        }
        .stButton button[kind="primary"]:hover {
            background: var(--brand-hover);
            border-color: var(--brand-hover);
        }
        .stButton button[kind="secondary"] {
            background: var(--surface);
            border-color: #CBD7E6;
            color: var(--ink) !important;
        }
        [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {
            background: var(--surface);
            color: var(--ink) !important;
            border-radius: 9px;
        }
        hr { border-color: var(--line); }

        @media (max-width: 700px) {
            [data-testid="stMainBlockContainer"] {
                padding: 1rem .8rem 2rem;
            }
            h1 { margin-bottom: .25rem; }
            [data-testid="stMetric"] { padding: 11px 12px; }
            [data-testid="stMetricValue"] { font-size: 1.25rem; }
            [data-testid="stTabs"] [data-baseweb="tab-list"] {
                gap: 2px;
                overflow-x: auto;
                flex-wrap: nowrap;
            }
            [data-testid="stTabs"] button[role="tab"] {
                padding: .45rem .65rem;
                font-size: .85rem;
                white-space: nowrap;
            }
            .stButton button, [data-testid="stLinkButton"] a {
                width: 100%;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
