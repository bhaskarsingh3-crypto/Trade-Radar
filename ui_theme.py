import streamlit as st


def apply_dashboard_theme():
    """Shared, mobile-first visual system for all scanner pages."""
    st.markdown(
        """
        <style>
        :root {
            --canvas: #F3F6FA;
            --surface: #FFFFFF;
            --surface-soft: #F8FAFD;
            --ink: #172B4D;
            --muted: #6B7C93;
            --line: #E3EAF2;
            --navy: #17365D;
            --blue: #2563EB;
            --blue-soft: #EAF1FF;
            --teal: #0F8B78;
            --green-soft: #E9F7F1;
            --amber-soft: #FFF6E5;
            --red-soft: #FFF0EF;
        }

        .stApp { background: var(--canvas); color: var(--ink); }
        [data-testid="stHeader"] { background: rgba(243,246,250,.94); }
        [data-testid="stSidebar"] { background: #EAF0F7; border-right: 1px solid #DDE6F0; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #435873; }
        .block-container {
            max-width: 1480px;
            padding-top: 1.35rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3, h4 { color: var(--navy) !important; letter-spacing: -.028em; }
        h1 { font-size: clamp(1.7rem, 3vw, 2.35rem) !important; font-weight: 780 !important; }
        h2 { font-size: 1.38rem !important; font-weight: 730 !important; }
        h3 { font-size: 1.08rem !important; font-weight: 700 !important; }
        p, label, .stMarkdown, [data-testid="stWidgetLabel"] { color: #344861; }
        [data-testid="stCaptionContainer"] p { color: var(--muted) !important; font-size: .82rem; }

        /* Clean section rhythm and elevated content surfaces */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 16px;
            box-shadow: 0 3px 14px rgba(23,54,93,.045);
        }
        [data-testid="stExpander"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 13px;
        }
        [data-testid="stExpander"] summary { font-weight: 680; color: var(--navy); }
        hr { border-color: var(--line); margin: 1.2rem 0; }

        /* Metrics: stronger hierarchy, consistent spacing */
        [data-testid="stMetric"] {
            background: linear-gradient(180deg, #FFFFFF 0%, #FBFCFE 100%);
            border: 1px solid var(--line);
            border-radius: 13px;
            padding: 13px 15px;
            box-shadow: 0 2px 8px rgba(23,54,93,.035);
        }
        [data-testid="stMetricLabel"] {
            color: var(--muted) !important;
            font-size: .76rem !important;
            font-weight: 650 !important;
        }
        [data-testid="stMetricValue"] {
            color: var(--navy) !important;
            font-size: 1.55rem !important;
            font-weight: 780 !important;
            letter-spacing: -.035em;
        }
        [data-testid="stMetricDelta"] { font-size: .78rem !important; }

        /* Tabs and navigation */
        .stTabs [data-baseweb="tab-list"] {
            gap: 7px;
            border-bottom: 1px solid var(--line);
            padding-bottom: 3px;
        }
        .stTabs [data-baseweb="tab"] {
            height: 42px;
            padding: 0 15px;
            color: var(--muted);
            border-radius: 10px 10px 0 0;
            font-weight: 680;
        }
        .stTabs [aria-selected="true"] {
            color: var(--blue) !important;
            border-bottom-color: var(--blue) !important;
        }
        [data-testid="stPageLink"] a {
            border: 1px solid #DCE6F2;
            border-radius: 10px;
            background: #F8FAFD;
            font-weight: 650;
        }

        /* Buttons and controls */
        .stButton button, .stLinkButton a {
            min-height: 2.65rem;
            border-radius: 10px;
            font-weight: 680;
            border: 1px solid #D6E1EE;
            transition: transform .12s ease, box-shadow .12s ease;
        }
        .stButton button:hover, .stLinkButton a:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(23,54,93,.10);
        }
        .stButton button[kind="primary"] {
            background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
            border-color: #2563EB;
            color: #FFFFFF !important;
            box-shadow: 0 4px 12px rgba(37,99,235,.18);
        }
        .stButton button[kind="primary"]:hover {
            background: #1D4ED8;
            border-color: #1D4ED8;
        }
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            background: #FFFFFF;
            color: var(--ink) !important;
            border-radius: 9px;
            border-color: #D9E3EF;
        }

        /* Data tables */
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            background: var(--surface);
            border: 1px solid var(--line);
            border-radius: 12px;
            overflow: hidden;
        }
        [data-testid="stDataFrame"] [role="columnheader"] {
            background: #F3F6FA;
            color: var(--navy);
            font-weight: 700;
        }
        [data-testid="stProgressBar"] > div > div { background: var(--teal); }

        /* Alerts are quieter and easier to scan */
        [data-testid="stAlert"] { border-radius: 12px; border-width: 1px; }
        [data-testid="stAlert"] p { font-weight: 550; }

        @media (max-width: 700px) {
            .block-container { padding: .9rem .75rem 2rem .75rem; }
            h1 { font-size: 1.55rem !important; }
            h2 { font-size: 1.17rem !important; }
            h3 { font-size: 1rem !important; }
            [data-testid="stMetric"] { padding: 9px 10px; border-radius: 11px; }
            [data-testid="stMetricValue"] { font-size: 1.22rem !important; }
            [data-testid="stMetricLabel"] { font-size: .70rem !important; }
            .stTabs [data-baseweb="tab"] { padding: 0 10px; font-size: .78rem; }
            [data-testid="stDataFrame"] { font-size: .80rem; }
            .stButton button, .stLinkButton a { min-height: 2.8rem; }
            [data-testid="stVerticalBlockBorderWrapper"] { border-radius: 13px; }
        }

        @media (prefers-reduced-motion: reduce) {
            .stButton button, .stLinkButton a { transition: none; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
