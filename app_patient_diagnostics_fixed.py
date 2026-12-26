"""IHS x Sehat Plus — Frontend page.

This page stays on the client's URL and displays the backend app (login,
registration requests, dashboard, etc.) inside a full-width frame. All logic,
data and credentials live in the backend app deployed under the developer's
account.

Set in .streamlit/secrets.toml or Streamlit Cloud -> App settings -> Secrets:

[backend]
url = "https://ihsbackend.streamlit.app"
access_token = "SAME-TOKEN-AS-BACKEND"
"""

import html
import os
import urllib.parse

import streamlit as st
from streamlit.components.v1 import html as components_html

st.set_page_config(
    page_title="IHS × Sehat Plus",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    [data-testid="stHeader"], [data-testid="stSidebar"],
    [data-testid="stToolbar"], footer { display: none; }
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


BACKEND_URL, ACCESS_TOKEN = _backend_config()


def _app_url(view: str | None = None) -> str:
    params = {
        key: value
        for key, value in st.query_params.items()
        if key not in {"access_token", "view"}
    }
    if view:
        params["view"] = view
    elif st.query_params.get("view"):
        params["view"] = st.query_params.get("view")
    if ACCESS_TOKEN:
        params["access_token"] = ACCESS_TOKEN
    suffix = ("?" + urllib.parse.urlencode(params)) if params else ""
    return BACKEND_URL + suffix


def _message(title: str, body: str) -> None:
    st.markdown(
        "<div style='min-height:85vh;display:flex;align-items:center;justify-content:center;"
        "font-family:system-ui,sans-serif;padding:20px;'>"
        "<div style='background:#fff;border:1px solid #e5e7eb;border-radius:14px;"
        "padding:28px 32px;max-width:460px;width:100%;text-align:center;'>"
        f"<div style='font-size:1.1rem;font-weight:700;color:#0f172a;margin-bottom:8px;'>{title}</div>"
        f"<div style='font-size:.9rem;color:#4b5563;line-height:1.5;'>{body}</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )


if not BACKEND_URL.startswith(("https://", "http://")):
    _message(
        "Backend not configured",
        "Add <code>[backend] url</code> and <code>access_token</code> in this app's secrets.",
    )
else:
    frame_url = _app_url()
    safe_frame = html.escape(frame_url, quote=True)
    safe_signin = html.escape(_app_url("login"), quote=True)
    safe_register = html.escape(_app_url("register"), quote=True)

    # Small header stays on the client's URL; the backend app fills the page below it.
    st.markdown(
        "<div style='height:48px;background:#ffffff;border-bottom:1px solid #e5e7eb;"
        "display:flex;align-items:center;justify-content:space-between;padding:0 18px;"
        "font-family:system-ui,-apple-system,sans-serif;'>"
        "<div style='font-weight:700;font-size:.95rem;color:#0f172a;'>IHS × Sehat Plus</div>"
        "<div style='display:flex;gap:16px;align-items:center;'>"
        f"<a href='{safe_signin}' target='_blank' rel='noopener'"
        "style='font-size:.8rem;color:#2563eb;text-decoration:none;font-weight:600;'>Sign in ↗</a>"
        f"<a href='{safe_register}' target='_blank' rel='noopener'"
        "style='font-size:.8rem;color:#2563eb;text-decoration:none;font-weight:600;'>"
        "Request registration ↗</a></div></div>",
        unsafe_allow_html=True,
    )

    # st.markdown strips <iframe>; use st.iframe (Streamlit >= 1.67) or the
    # component HTML fallback so the backend login/app renders on this page.
    if hasattr(st, "iframe"):
        st.iframe(frame_url, height=900)
    else:
        components_html(
            "<style>html,body{margin:0;padding:0;overflow:hidden;}"
            "iframe{display:block;width:100%;height:100vh;border:0;}</style>"
            f"<iframe src='{safe_frame}' title='IHS Smart Clinic'></iframe>",
            height=900,
            scrolling=False,
        )
