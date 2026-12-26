"""Thin frontend shell for the IHS x Sehat Plus app.

All application logic, data access, authentication and credentials live in the
backend app, which is deployed separately under the developer's own account.
This file only loads that backend inside a full-screen frame.

Set the backend URL and access token in .streamlit/secrets.toml (local) or
App settings -> Secrets (Streamlit Cloud):

[backend]
url = "https://YOUR-BACKEND-APP.streamlit.app"
access_token = "SAME-TOKEN-AS-BACKEND"
"""

import html
import os
import time
import urllib.parse

import requests
import streamlit as st
from streamlit.components.v1 import html as components_html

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


def _backend_online(url: str) -> bool:
    now = time.time()
    cached = st.session_state.get("frontend_health_check") or {}
    if cached.get("url") == url and now - float(cached.get("at", 0)) < 20:
        return bool(cached["ok"])
    try:
        response = requests.get(url + "/_stcore/health", timeout=6)
        ok = response.status_code == 200 and "ok" in response.text.lower()
    except Exception:
        ok = False
    st.session_state.frontend_health_check = {"url": url, "ok": ok, "at": now}
    return ok


def _card(title: str, body: str, tone: str = "#b91c1c", bg: str = "#fef2f2") -> None:
    st.markdown(
        f"<div style='min-height:80vh;display:flex;align-items:center;justify-content:center;"
        f"font-family:system-ui,-apple-system,sans-serif;padding:20px;'>"
        f"<div style='background:#ffffff;border:1px solid #e5e7eb;border-radius:14px;"
        f"padding:28px 32px;max-width:480px;width:100%;box-shadow:0 1px 3px rgba(0,0,0,.04);'>"
        f"<div style='font-size:1.1rem;font-weight:700;color:{tone};margin-bottom:10px;'>{title}</div>"
        f"<div style='font-size:.92rem;color:#4b5563;line-height:1.5;'>{body}</div>"
        f"</div></div>",
        unsafe_allow_html=True,
    )


BACKEND_URL, ACCESS_TOKEN = _backend_config()

if not BACKEND_URL.startswith(("https://", "http://")):
    _card(
        "Backend not configured",
        "Set <code>[backend] url</code> and <code>access_token</code> in this app's secrets.",
    )
elif not _backend_online(BACKEND_URL):
    _card(
        "Application is temporarily unavailable",
        "Please try again shortly.",
    )
    if st.button("Retry", use_container_width=True):
        st.session_state.pop("frontend_health_check", None)
        st.rerun()
else:
    def _app_url(view: str | None = None) -> str:
        # Forward non-sensitive query parameters (e.g. ?view=doctors) to the backend.
        forwarded = {
            key: value
            for key, value in st.query_params.items()
            if key not in {"access_token", "view"}
        }
        if view:
            forwarded["view"] = view
        elif st.query_params.get("view"):
            forwarded["view"] = st.query_params.get("view")
        if ACCESS_TOKEN:
            forwarded["access_token"] = ACCESS_TOKEN
        suffix = ("?" + urllib.parse.urlencode(forwarded)) if forwarded else ""
        return BACKEND_URL + suffix

    frame_url = _app_url()
    safe_frame_url = html.escape(frame_url, quote=True)
    sign_in_url = html.escape(_app_url("login"), quote=True)
    register_url = html.escape(_app_url("register"), quote=True)

    st.markdown(
        "<div style='height:52px;background:#ffffff;border-bottom:1px solid #e5e7eb;"
        "display:flex;align-items:center;justify-content:space-between;padding:0 18px;"
        "font-family:system-ui,-apple-system,sans-serif;'>"
        "<div style='font-weight:700;font-size:.95rem;color:#0f172a;'>IHS × Sehat Plus</div>"
        "<div style='display:flex;gap:18px;align-items:center;'>"
        f"<a href='{sign_in_url}' target='_blank' rel='noopener'"
        "style='font-size:.82rem;color:#2563eb;text-decoration:none;font-weight:600;'>"
        "Sign in ↗</a>"
        f"<a href='{register_url}' target='_blank' rel='noopener'"
        "style='font-size:.82rem;color:#2563eb;text-decoration:none;font-weight:600;'>"
        "Request registration ↗</a>"
        f"<a href='{safe_frame_url}' target='_blank' rel='noopener'"
        "style='font-size:.82rem;color:#2563eb;text-decoration:none;font-weight:600;'>"
        "Open full app ↗</a></div></div>",
        unsafe_allow_html=True,
    )
    # st.markdown strips <iframe> via DOMPurify. Use st.iframe on Streamlit >= 1.67,
    # with a components.html fallback for older installations.
    if hasattr(st, "iframe"):
        st.iframe(frame_url, height="stretch")
    else:
        components_html(
            "<style>html,body{margin:0;padding:0;overflow:hidden;}"
            "iframe{display:block;width:100%;height:100vh;border:0;}</style>"
            f"<iframe src='{safe_frame_url}' title='IHS Smart Clinic' "
            "allow='clipboard-read; clipboard-write'></iframe>",
            height=1000,
            scrolling=False,
        )
