"""IHS x Sehat Plus — Frontend entry page.

This app is the client-facing frontend. Login, registration requests and the
full application are served by the backend app deployed under the developer's
account. No data, credentials or backend code are stored here.

Set in .streamlit/secrets.toml or Streamlit Cloud -> App settings -> Secrets:

[backend]
url = "https://ihsbackend.streamlit.app"
access_token = "SAME-TOKEN-AS-BACKEND"
"""

import html
import os
import urllib.parse

import streamlit as st

st.set_page_config(
    page_title="IHS × Sehat Plus",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    [data-testid="stHeader"], [data-testid="stSidebar"],
    [data-testid="stToolbar"], footer { display: none; }
    .block-container { padding: 0 !important; max-width: 100% !important; }
    .stApp { background: #f4f7fb; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _backend_config() -> tuple[str, str]:
    try:
        secrets = st.secrets.get("backend", {}) or {}
    except Exception:
        secrets = {}
    url = str(
        secrets.get("url", "") or os.environ.get("BACKEND_APP_URL", "")
    ).strip().rstrip("/")
    token = str(
        secrets.get("access_token", "") or os.environ.get("BACKEND_ACCESS_TOKEN", "")
    ).strip()
    return url, token


BACKEND_URL, ACCESS_TOKEN = _backend_config()


def _backend_link(view: str | None = None) -> str:
    params = {
        key: value
        for key, value in st.query_params.items()
        if key not in {"access_token", "view"}
    }
    if view:
        params["view"] = view
    if ACCESS_TOKEN:
        params["access_token"] = ACCESS_TOKEN
    suffix = ("?" + urllib.parse.urlencode(params)) if params else ""
    return html.escape(BACKEND_URL + suffix, quote=True)


if not BACKEND_URL.startswith(("https://", "http://")):
    st.markdown(
        "<div style='min-height:90vh;display:flex;align-items:center;justify-content:center;"
        "font-family:system-ui,sans-serif;padding:20px;'>"
        "<div style='background:#fff;border:1px solid #e5e7eb;border-radius:14px;padding:28px;"
        "max-width:440px;text-align:center;'>"
        "<div style='font-weight:700;font-size:1.1rem;color:#0f172a;margin-bottom:8px;'>"
        "IHS × Sehat Plus</div>"
        "<div style='color:#4b5563;font-size:.9rem;'>Backend is not configured."
        " Add <code>[backend] url</code> and <code>access_token</code> in secrets.</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )
else:
    sign_in = _backend_link("login")
    register = _backend_link("register")
    full_app = _backend_link()

    st.markdown(
        "<div style='min-height:92vh;display:flex;align-items:center;justify-content:center;"
        "font-family:system-ui,-apple-system,sans-serif;padding:20px;'>"
        "<div style='background:#ffffff;border:1px solid #e5e7eb;border-radius:16px;"
        "padding:36px 34px;max-width:440px;width:100%;text-align:center;"
        "box-shadow:0 4px 20px rgba(15,23,42,.06);'>"
        "<div style='width:64px;height:64px;border-radius:16px;background:#e0f2fe;color:#0369a1;"
        "display:flex;align-items:center;justify-content:center;font-size:1.7rem;font-weight:700;"
        "margin:0 auto 16px;'>IHS</div>"
        "<div style='font-size:1.4rem;font-weight:700;color:#0f172a;margin-bottom:6px;'>"
        "IHS × Sehat Plus</div>"
        "<div style='font-size:.9rem;color:#64748b;margin-bottom:26px;'>"
        "Smart Clinic &amp; AI Healthcare Platform</div>"
        f"<a href='{sign_in}' style='display:block;background:#0284c7;color:#ffffff;"
        "padding:12px 18px;border-radius:10px;text-decoration:none;font-weight:600;"
        "font-size:.95rem;margin-bottom:12px;'>Sign in ↗</a>"
        f"<a href='{register}' style='display:block;background:#ffffff;color:#0369a1;"
        "border:1px solid #bae6fd;padding:12px 18px;border-radius:10px;text-decoration:none;"
        "font-weight:600;font-size:.95rem;margin-bottom:18px;'>"
        "Submit registration request ↗</a>"
        f"<a href='{full_app}' style='font-size:.82rem;color:#64748b;"
        "text-decoration:none;'>Open full application ↗</a>"
        "</div></div>",
        unsafe_allow_html=True,
    )
