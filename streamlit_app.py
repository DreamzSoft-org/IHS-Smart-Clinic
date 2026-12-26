"""Thin frontend entry for the IHS x Sehat Plus app.

All application logic, login, registration requests, data and credentials live
in the backend app deployed under the developer's own account. This frontend
sends visitors straight to that backend (carrying the access token), so the
login page always loads reliably on any browser or device.

Set in .streamlit/secrets.toml (local) or App settings -> Secrets (Cloud):

[backend]
url = "https://YOUR-BACKEND-APP.streamlit.app"
access_token = "SAME-TOKEN-AS-BACKEND"
"""

import html
import os
import urllib.parse

import streamlit as st

st.set_page_config(
    page_title="SMART Clinic",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    [data-testid="stHeader"] { display: none; }
    [data-testid="stSidebar"] { display: none; }
    [data-testid="stToolbar"] { display: none; }
    footer { display: none; }
    .block-container { padding: 0 !important; max-width: 100% !important; }
    .stApp { background: #f8fafc; }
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


def _card(title: str, body: str) -> None:
    st.markdown(
        "<div style='min-height:85vh;display:flex;align-items:center;justify-content:center;"
        "font-family:system-ui,-apple-system,sans-serif;padding:20px;'>"
        "<div style='background:#ffffff;border:1px solid #e5e7eb;border-radius:14px;"
        "padding:28px 32px;max-width:480px;width:100%;box-shadow:0 1px 3px rgba(0,0,0,.04);'>"
        f"<div style='font-size:1.1rem;font-weight:700;color:#0f172a;margin-bottom:10px;'>{title}</div>"
        f"<div style='font-size:.92rem;color:#4b5563;line-height:1.5;'>{body}</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )


BACKEND_URL, ACCESS_TOKEN = _backend_config()

if not BACKEND_URL.startswith(("https://", "http://")):
    _card(
        "Backend not configured",
        "Set <code>[backend] url</code> and <code>access_token</code> in this app's secrets.",
    )
else:
    forwarded = {
        key: value
        for key, value in st.query_params.items()
        if key not in {"access_token"}
    }
    if ACCESS_TOKEN:
        forwarded["access_token"] = ACCESS_TOKEN
    suffix = ("?" + urllib.parse.urlencode(forwarded)) if forwarded else ""
    target_url = BACKEND_URL + suffix
    safe_url = html.escape(target_url, quote=True)

    body = (
        "<div style='min-height:85vh;display:flex;align-items:center;justify-content:center;"
        "font-family:system-ui,-apple-system,sans-serif;padding:20px;'>"
        "<div style='background:#ffffff;border:1px solid #e5e7eb;border-radius:14px;"
        "padding:28px 32px;max-width:440px;width:100%;text-align:center;"
        "box-shadow:0 1px 3px rgba(0,0,0,.04);'>"
        "<div style='font-size:1.15rem;font-weight:700;color:#0f172a;margin-bottom:10px;'>"
        "IHS × Sehat Plus</div>"
        "<div style='font-size:.92rem;color:#4b5563;margin-bottom:18px;'>"
        "Opening the application…</div>"
        f"<a href='{safe_url}' style='display:inline-block;background:#2563eb;color:#ffffff;"
        "padding:10px 20px;border-radius:8px;text-decoration:none;font-weight:600;font-size:.9rem;'>"
        "Continue to app ↗</a></div></div>"
        f"<script>window.location.replace({html.escape(target_url, quote=True)});</script>"
    )
    if hasattr(st, "html"):
        st.html(body)
    else:
        st.markdown(body, unsafe_allow_html=True)
