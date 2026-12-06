"""Shared mobile / tablet layout layer for the IHS Smart Clinic portal.

Streamlit stacks ``st.columns`` on its own only below 640 px, and the portal
adds fixed-height dashboard tiles, three-column marketing grids and
desktop-sized hero sections on top. On a phone that leaves cards clipped,
forms squeezed and wide tables pushing the page sideways.

``inject_mobile_css()`` adds one stylesheet made entirely of media queries, so
the desktop layout is untouched while phones and small tablets get:

* every column row stacked into a single readable column,
* dashboard / hero / tool cards that grow with their content,
* finger-sized buttons, inputs and tabs that scroll instead of clipping,
* tables, code blocks, images and iframes that stay inside the screen,
* a lighter login background that no longer relies on fixed attachment.

The stylesheet is re-emitted on every Streamlit run (Streamlit rebuilds the
page each rerun), so call it unconditionally from the entry point.
"""

from __future__ import annotations

import streamlit as st

MOBILE_CSS = """
<style id="ihs-responsive-ui">
    /* =====================================================
       IHS responsive layer: tablet and phone
       All rules live in media queries so desktop is unchanged.
       ===================================================== */

    /* ---------- Tablets / small laptops ---------- */
    @media (max-width: 1024px) {
        .main .block-container,
        div[data-testid="stMainBlockContainer"] {
            max-width: 100% !important;
            padding-left: 1.25rem !important;
            padding-right: 1.25rem !important;
        }

        .hero-box,
        .welcome-hero,
        .patient-search-hero,
        .hero-wrap {
            padding: 1.6rem 1.5rem !important;
            border-radius: 20px !important;
        }

        .hero-box h1,
        .welcome-hero h1,
        .patient-search-hero h1,
        .hero-wrap .hero-title {
            font-size: 1.8rem !important;
            line-height: 1.25 !important;
        }
    }

    /* ---------- Phones and small tablets ---------- */
    @media (max-width: 768px) {
        .main .block-container,
        div[data-testid="stMainBlockContainer"] {
            max-width: 100% !important;
            padding-top: 0.9rem !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
            padding-bottom: 2.5rem !important;
        }

        /* Nothing may push the page sideways on a narrow screen. */
        html,
        body,
        .stApp,
        [data-testid="stAppViewContainer"] {
            overflow-x: hidden !important;
        }

        /* Streamlit only wraps columns below 640 px. Force one readable
           column per row on all phone-sized screens. */
        div[data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            row-gap: 0.85rem !important;
        }

        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
            flex: 1 1 100% !important;
            width: 100% !important;
            min-width: 100% !important;
            max-width: 100% !important;
        }

        /* Spacer columns on the desktop grid add empty rows on a phone. */
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:empty,
        div[data-testid="stHorizontalBlock"]
            > div[data-testid="stColumn"]:has(> div[data-testid="stVerticalBlock"]:empty) {
            display: none !important;
        }

        /* Fixed-height dashboard tiles would clip long copy on a phone. */
        .tool-card {
            height: auto !important;
            min-height: 0 !important;
            max-height: none !important;
            padding: 1.05rem 1.15rem !important;
        }

        .tool-text {
            min-height: 0 !important;
        }

        .tool-icon {
            height: 2.7rem !important;
            min-height: 2.7rem !important;
        }

        .tool-icon img {
            width: 2.7rem !important;
            height: 2.7rem !important;
            max-width: 2.7rem !important;
            max-height: 2.7rem !important;
        }

        /* Hero / marketing blocks */
        .hero-box,
        .welcome-hero,
        .patient-search-hero,
        .hero-wrap {
            padding: 1.15rem 1.05rem !important;
            border-radius: 18px !important;
            margin-bottom: 1rem !important;
        }

        .hero-box h1,
        .welcome-hero h1,
        .patient-search-hero h1,
        .hero-wrap .hero-title {
            font-size: 1.45rem !important;
            line-height: 1.28 !important;
        }

        .hero-box p,
        .welcome-hero p,
        .patient-search-hero p,
        .hero-wrap .hero-sub {
            font-size: 0.95rem !important;
        }

        .welcome-hero::after,
        .patient-search-hero::after,
        .hero-wrap::before {
            display: none !important;
        }

        .search-tip-grid {
            grid-template-columns: 1fr !important;
        }

        /* Headings sized for a desktop column are too large on a phone. */
        .stApp h1,
        div[data-testid="stMarkdownContainer"] h1 {
            font-size: 1.55rem !important;
            line-height: 1.25 !important;
        }

        .stApp h2,
        div[data-testid="stMarkdownContainer"] h2 {
            font-size: 1.3rem !important;
            line-height: 1.3 !important;
        }

        .stApp h3,
        div[data-testid="stMarkdownContainer"] h3 {
            font-size: 1.12rem !important;
            line-height: 1.35 !important;
        }

        .stApp .login-title {
            font-size: 1.4rem !important;
            line-height: 1.25 !important;
        }

        .stApp .login-subtitle {
            font-size: 0.95rem !important;
        }

        .login-smile-banner {
            padding: 6px 8px !important;
            margin: 10px auto !important;
        }

        .login-smile-banner img {
            max-width: 100% !important;
        }

        /* Forms and inputs: comfortable touch targets. */
        div[data-testid="stForm"] {
            padding: 1.1rem 0.95rem 0.6rem 0.95rem !important;
            border-radius: 20px !important;
        }

        div[data-baseweb="input"],
        div[data-baseweb="select"] > div {
            min-height: 48px !important;
        }

        /* Buttons fill the row and stay finger-friendly. */
        div.stButton > button,
        div[data-testid="stFormSubmitButton"] > button,
        div[data-testid="stDownloadButton"] > button,
        div[data-testid="stLinkButton"] > a {
            width: 100% !important;
            min-height: 46px !important;
        }

        /* Tabs scroll horizontally instead of squashing their labels. */
        div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
            overflow-x: auto !important;
            flex-wrap: nowrap !important;
            scrollbar-width: thin;
            -webkit-overflow-scrolling: touch;
        }

        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            flex: 0 0 auto !important;
            white-space: nowrap !important;
            padding-left: 0.7rem !important;
            padding-right: 0.7rem !important;
            font-size: 0.85rem !important;
        }

        /* Metrics, alerts, captions and expanders */
        div[data-testid="stMetric"] {
            padding: 0.75rem !important;
        }

        div[data-testid="stMetricValue"] {
            font-size: 1.45rem !important;
        }

        div[data-testid="stMetricLabel"] p {
            font-size: 0.78rem !important;
        }

        div[data-testid="stAlert"] {
            padding: 0.6rem 0.7rem !important;
        }

        div[data-testid="stCaptionContainer"] {
            padding: 0.8rem 0.9rem !important;
        }

        /* Inline HTML grids written directly in the report pages. */
        div[data-testid="stMarkdownContainer"] div[style*="grid-template-columns"] {
            grid-template-columns: 1fr !important;
            gap: 8px !important;
        }

        /* Pricing rows */
        .plan-row {
            grid-template-columns: 1fr !important;
            gap: 4px !important;
        }

        .plan-row .plan-price {
            text-align: left !important;
        }

        /* Tables scroll rather than widening the page. */
        div[data-testid="stTable"] {
            overflow-x: auto !important;
        }

        div[data-testid="stTable"] table {
            font-size: 0.78rem !important;
        }

        div[data-testid="stDataFrame"] {
            max-width: 100% !important;
        }

        /* Images, code and embedded components stay inside the screen. */
        div[data-testid="stImage"] img,
        div[data-testid="stMarkdownContainer"] img {
            max-width: 100% !important;
            height: auto !important;
        }

        div[data-testid="stCodeBlock"] pre,
        div[data-testid="stCodeBlock"] code {
            white-space: pre-wrap !important;
            overflow-wrap: anywhere !important;
        }

        div[data-testid="stMarkdownContainer"] p,
        div[data-testid="stMarkdownContainer"] li,
        div[data-testid="stMarkdownContainer"] a {
            overflow-wrap: anywhere;
        }

        div[data-testid="stCustomComponentV1"] iframe,
        iframe[title] {
            max-width: 100% !important;
        }

        /* The tiled login background is scaled for desktop screens. */
        html body .stApp,
        html body [data-testid="stAppViewContainer"] {
            background-size: 360px 360px !important;
            background-attachment: scroll !important;
        }

        /* Radio / checkbox rows wrap instead of overflowing. */
        div[role="radiogroup"] {
            flex-wrap: wrap !important;
        }

        div[role="radiogroup"] label,
        div[role="radiogroup"] label p,
        div[data-testid="stRadio"] label p {
            white-space: normal !important;
            overflow-wrap: anywhere;
        }

        div[data-testid="stRadio"] {
            overflow: visible !important;
        }

        div[data-testid="stCheckbox"] label,
        div[data-testid="stRadio"] label {
            min-height: 40px;
        }
    }

    /* ---------- Small phones ---------- */
    @media (max-width: 480px) {
        .main .block-container,
        div[data-testid="stMainBlockContainer"] {
            padding-left: 0.65rem !important;
            padding-right: 0.65rem !important;
        }

        .hero-box h1,
        .welcome-hero h1,
        .patient-search-hero h1,
        .hero-wrap .hero-title,
        .stApp .login-title {
            font-size: 1.28rem !important;
        }

        .stApp h1,
        div[data-testid="stMarkdownContainer"] h1 {
            font-size: 1.35rem !important;
        }

        .stApp h2,
        div[data-testid="stMarkdownContainer"] h2 {
            font-size: 1.18rem !important;
        }

        section[data-testid="stSidebar"] {
            width: 88vw !important;
            max-width: 100vw !important;
        }

        div[data-testid="stMetricValue"] {
            font-size: 1.25rem !important;
        }
    }
</style>
"""


def inject_mobile_css() -> None:
    """Inject the shared responsive stylesheet into the current Streamlit page."""
    st.markdown(MOBILE_CSS, unsafe_allow_html=True)
