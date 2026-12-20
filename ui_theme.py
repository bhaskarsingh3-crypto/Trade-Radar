import streamlit as st


def apply_dashboard_theme():
    """Shared dark, mobile-first trading-terminal visual system."""
    st.markdown(
        """
        <style>
        :root {
            --canvas: #0B1220;
            --surface: #111C2E;
            --surface-soft: #162338;
            --ink: #E7EEF8;
            --muted: #91A3BB;
            --line: #26364D;
            --navy: #E7EEF8;
            --blue: #60A5FA;
            --teal: #2DD4BF;
            --green: #34D399;
            --amber: #FBBF24;
            --red: #FB7185;
        }

        .stApp {
            background:
                radial-gradient(ellipse at 50% -20%, rgba(37,99,235,.16), transparent 48%),
                var(--canvas);
            color: var(--ink);
        }
        [data-testid="stHeader"] {
            background: rgba(11,18,32,.94);
        }
        [data-testid="stSidebar"] {
            background: #0E192A;
            border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: #B5C4D8;
        }
        .block-container {
            max-width: 1480px;
            padding-top: 1.35rem;
            padding-bottom: 3rem;
        }

        h1, h2, h3, h4 {
            color: #F1F5FB !important;
            letter-spacing: -.028em;
        }
        h1 {
            font-size: clamp(1.7rem, 3vw, 2.35rem) !important;
            font-weight: 780 !important;
        }
        h2 { font-size: 1.38rem !important; font-weight: 730 !important; }
        h3 { font-size: 1.08rem !important; font-weight: 700 !important; }
        p, label, .stMarkdown, [data-testid="stWidgetLabel"] {
            color: #C4D0E0;
        }
        [data-testid="stCaptionContainer"] p {
            color: var(--muted) !important;
            font-size: .82rem;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(145deg, #142238, #101A2B);
            border: 1px solid var(--line);
            border-radius: 16px;
            box-shadow: 0 8px 24px rgba(0,0,0,.16);
        }
        [data-testid="stExpander"] {
            background: #111C2E;
            border: 1px solid var(--line);
            border-radius: 13px;
        }
        [data-testid="stExpander"] summary {
            font-weight: 680;
            color: #E7EEF8;
        }
        hr { border-color: var(--line); margin: 1.2rem 0; }

        [data-testid="stMetric"] {
            background: linear-gradient(160deg, #172840 0%, #111C2E 100%);
            border: 1px solid #2A3D58;
            border-radius: 13px;
            padding: 13px 15px;
            box-shadow: 0 4px 14px rgba(0,0,0,.12);
        }
        [data-testid="stMetricLabel"] {
            color: #9FB0C7 !important;
            font-size: .76rem !important;
            font-weight: 650 !important;
        }
        [data-testid="stMetricValue"] {
            color: #F3F7FC !important;
            font-size: 1.55rem !important;
            font-weight: 780 !important;
            letter-spacing: -.035em;
        }
        [data-testid="stMetricDelta"] { font-size: .78rem !important; }

        .stTabs [data-baseweb="tab-list"] {
            gap: 7px;
            border-bottom: 1px solid var(--line);
            padding-bottom: 3px;
        }
        .stTabs [data-baseweb="tab"] {
            height: 42px;
            padding: 0 15px;
            color: #9FB0C7;
            border-radius: 10px 10px 0 0;
            font-weight: 680;
        }
        .stTabs [aria-selected="true"] {
            color: var(--teal) !important;
            border-bottom-color: var(--teal) !important;
        }
        [data-testid="stPageLink"] a {
            border: 1px solid #2A3D58;
            border-radius: 10px;
            background: #15243A;
            color: #DCE8F7 !important;
            font-weight: 650;
        }

        .stButton button, .stLinkButton a {
            min-height: 2.65rem;
            border-radius: 10px;
            font-weight: 680;
            border: 1px solid #344A68;
            color: #E7EEF8;
            background: #172840;
            transition: transform .12s ease, box-shadow .12s ease;
        }
        .stButton button:hover, .stLinkButton a:hover {
            transform: translateY(-1px);
            box-shadow: 0 5px 16px rgba(0,0,0,.22);
            border-color: #52749E;
        }
        .stButton button[kind="primary"] {
            background: linear-gradient(135deg, #0F9F91 0%, #0D817C 100%);
            border-color: #20B7A8;
            color: #FFFFFF !important;
            box-shadow: 0 5px 16px rgba(13,148,136,.20);
        }
        .stButton button[kind="primary"]:hover {
            background: #0D9488;
            border-color: #2DD4BF;
        }
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        [data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
            background: #0E192A;
            color: #E7EEF8 !important;
            border-radius: 9px;
            border-color: #344A68;
        }
        [data-baseweb="popover"], [data-baseweb="menu"] {
            background: #142238;
            color: #E7EEF8;
        }

        [data-testid="stDataFrame"], [data-testid="stTable"] {
            background: #111C2E;
            border: 1px solid var(--line);
            border-radius: 12px;
            overflow: hidden;
        }
        [data-testid="stDataFrame"] [role="columnheader"] {
            background: #1A2A41;
            color: #E7EEF8;
            font-weight: 700;
        }
        [data-testid="stProgressBar"] > div > div {
            background: linear-gradient(90deg, #0F9F91, #2DD4BF);
        }
        /* Force Streamlit alerts (especially st.info) to retain dark-theme contrast. */
        [data-testid="stAlert"] {
            border-radius: 12px !important;
            border: 1px solid #344A68 !important;
            background: #17263B !important;
            color: #DCE7F5 !important;
        }
        [data-testid="stAlert"] > div,
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"],
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] span {
            background: transparent !important;
            color: #DCE7F5 !important;
            font-weight: 550;
        }
        [data-testid="stAlert"] svg {
            fill: #60A5FA !important;
            color: #60A5FA !important;
        }

        /* Keep code blocks, chart areas and embedded elements legible. */
        [data-testid="stCode"], pre, code {
            background: #0A1423 !important;
            color: #D7E5F7 !important;
            border-color: #2A3D58 !important;
        }
        [data-testid="stPlotlyChart"], [data-testid="stVegaLiteChart"] {
            border-radius: 12px;
        }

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
