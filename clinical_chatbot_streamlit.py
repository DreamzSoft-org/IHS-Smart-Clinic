"""Streamlit host for the Clinical Chatbot.

The UI is the chatbot's own ``clinical_chatbot/index.html``, rendered unchanged
inside Streamlit, so the hosted build looks exactly like the .bat build.

How it works (no UI is re-implemented in Streamlit widgets):

* ``index.html`` is loaded in an iframe through a small two-way Streamlit
  component that is generated at runtime from the chatbot folder, so editing
  ``index.html`` is all that is needed to change the UI.
* The page calls ``fetch('/api/...')`` and ``fetch('/agent/...')`` as usual. A
  tiny shim hands each call to Streamlit, and Python runs it against the
  chatbot's own FastAPI ``app`` in-process (no server, no extra port), so
  ``clinical_chatbot/app.py`` stays the single source of truth for behaviour.
* The signed-in user is taken from ``st.session_state.current_user`` and the
  bridge only lets a patient touch their own record.
"""
import asyncio
import base64
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import streamlit as st
from dotenv import load_dotenv
import streamlit.components.v1 as components

_BRIDGE_DIR = Path(__file__).resolve().parent
_CHATBOT_DIR = _BRIDGE_DIR / "clinical_chatbot"

_LLM_ENV_KEYS = [
    "GROQ_API_KEY", "GROQ_MODEL",
    "CEREBRAS_API_KEY", "CEREBRAS_MODEL",
    "GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_VISION_MODEL",
    "OPENROUTER_API_KEY", "OPENROUTER_MODEL",
    "OLLAMA_BASE_URL", "OLLAMA_MODEL",
]

_cached = None
_INIT_LOCK = threading.Lock()


# --- environment / credentials ------------------------------------------------

def _find_secret(key: str):
    """Return a secret by name, wherever it was pasted in the Secrets editor.

    A key pasted below a TOML table header (e.g. under [service_account]) ends
    up inside that table instead of at the top level, which made the app say
    "No AI provider is configured" although the key was there. Top level wins;
    otherwise any table is searched (case-insensitive name match).
    """
    wanted = {_norm_name(key)} | _KEY_ALIASES.get(key, set())
    entries, _ = _flatten_secrets()
    # Shallowest match wins (top level before anything inside a [section]).
    for path, value in sorted(entries, key=lambda item: item[0].count(".")):
        if _norm_name(path.rsplit(".", 1)[-1]) in wanted and str(value).strip():
            return value
    return None


def _norm_name(name: str) -> str:
    return "".join(ch for ch in str(name).upper() if ch.isalnum())


# Common alternative names people use for the same key in the Secrets box.
_KEY_ALIASES = {
    "GROQ_API_KEY": {"GROQAPIKEY", "GROQKEY", "GROQAPI", "GROQ"},
    "GEMINI_API_KEY": {"GEMINIAPIKEY", "GEMINIKEY", "GEMINI", "GOOGLEAPIKEY", "GOOGLEGEMINIAPIKEY", "GOOGLEAIAPIKEY"},
    "OPENROUTER_API_KEY": {"OPENROUTERAPIKEY", "OPENROUTERKEY"},
    "CEREBRAS_API_KEY": {"CEREBRASAPIKEY", "CEREBRASKEY"},
}


def _flatten_secrets():
    """All scalar secrets as (dotted.path, value), plus a load error if any.

    A TOML syntax error anywhere in the Secrets box makes Streamlit drop ALL
    secrets; the error text is returned so the page can show it.
    """
    entries = []
    try:
        root = st.secrets
        names = list(root.keys())
    except Exception as exc:  # missing or unparsable secrets
        return [], f"{type(exc).__name__}: {exc}"[:300]

    def walk(node, prefix, depth):
        for name in list(node.keys()):
            value = node[name]
            path = f"{prefix}.{name}" if prefix else str(name)
            if hasattr(value, "keys"):
                if depth < 3:
                    walk(value, path, depth + 1)
            else:
                entries.append((path, value))

    try:
        walk(root, "", 0)
    except Exception as exc:
        return entries, f"{type(exc).__name__}: {exc}"[:300]
    if not names:
        return [], "The Secrets box for this app is empty."
    return entries, None


def _secrets_overview() -> str:
    """Names (never values) of what this app can see in its Secrets."""
    entries, error = _flatten_secrets()
    if error:
        return f"Secrets could not be read: {error}"
    # The standard service-account fields are listed as one item; anything
    # else (e.g. an API key pasted under [service_account]) is shown by name.
    sa_fields = {"type", "project_id", "private_key_id", "private_key", "client_email", "client_id",
                 "auth_uri", "token_uri", "auth_provider_x509_cert_url", "client_x509_cert_url",
                 "universe_domain"}
    names = [path for path, _ in entries
             if not (path.startswith("service_account.") and path.split(".", 1)[1] in sa_fields)]
    if any(path.startswith("service_account.") for path, _ in entries):
        names.append("service_account (Google login)")
    return "Names this app sees in its Secrets: " + (", ".join(names) or "none")


def _ensure_cloud_env() -> bool:
    """Copy provider settings from Streamlit secrets into os.environ.

    Runs on every chatbot page render (cheap), so keys added in the Secrets
    editor are picked up without restarting the app. Returns True when an LLM
    setting changed, so the caller can rebuild the cached provider chain.
    """
    # Streamlit keeps empty placeholder provider keys in os.environ from
    # secrets.toml. python-dotenv's default override=False skips keys that
    # already exist even when empty, so fill only the empty ones explicitly.
    try:
        from dotenv import dotenv_values
        _local_env = dotenv_values(_CHATBOT_DIR / ".env")
    except Exception:
        _local_env = {}
    for key, value in _local_env.items():
        if value and not (os.environ.get(key) or "").strip():
            os.environ[key] = str(value).strip()
    try:
        cfg = st.secrets.get("google_config", {})
    except Exception:
        cfg = {}
    gs = cfg.get("google_sheet", {}) if hasattr(cfg, "get") else {}
    if hasattr(gs, "get") and gs.get("spreadsheet_id"):
        os.environ.setdefault("GOOGLE_SHEET_ID", str(gs["spreadsheet_id"]))
    changed = False
    for key in _LLM_ENV_KEYS:
        value = _find_secret(key)
        value = str(value).strip().strip('"').strip("'").strip() if value is not None else ""
        # A non-empty secret always wins, so an updated key replaces an old one.
        if value and os.environ.get(key) != value:
            os.environ[key] = value
            changed = True
    return changed


def _resolve_service_account_file() -> str:
    existing = os.environ.get("GOOGLE_SERVICE_ACCOUNT_FILE", "")
    if existing and os.path.isfile(existing):
        return existing
    for path in (_BRIDGE_DIR / "service_account.json", _CHATBOT_DIR / "service_account.json"):
        if path.is_file():
            os.environ["GOOGLE_SERVICE_ACCOUNT_FILE"] = str(path)
            return str(path)
    try:
        sa = st.secrets.get("service_account")
    except Exception:
        sa = None
    if sa:
        fd, path = tempfile.mkstemp(suffix="-service-account.json")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(sa), handle)
        os.environ["GOOGLE_SERVICE_ACCOUNT_FILE"] = path
        return path
    return ""


# --- loading the chatbot backend ----------------------------------------------

def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def ensure_chatbot_ready() -> dict:
    """Import the chatbot backend once per process.

    The chatbot's ``agents.py`` / ``app.py`` and the Full Diagnostics page's
    ``agents`` package both want the bare module name ``agents``. The chatbot
    copies are registered under ``clinical_chatbot.*`` and ``agents`` is only
    pointed at ours while ``app.py`` runs its ``from agents import ...`` line,
    then restored, so the other page is unaffected.
    """
    global _cached
    with _INIT_LOCK:
        if _cached is not None:
            return _cached
        os.environ["CDSS_DIRECT_TOOLS"] = "1"
        _ensure_cloud_env()
        _resolve_service_account_file()
        chatbot_dir = str(_CHATBOT_DIR)
        if chatbot_dir not in sys.path:
            sys.path.insert(0, chatbot_dir)
        import database as cb_database
        import mcp_tools as cb_tools
        cb_sessions = _load_module("clinical_chatbot.sessions", _CHATBOT_DIR / "sessions.py")
        cb_agents = _load_module("clinical_chatbot.agents", _CHATBOT_DIR / "agents.py")
        previous = sys.modules.get("agents")
        sys.modules["agents"] = cb_agents
        try:
            cb_app = _load_module("clinical_chatbot.app", _CHATBOT_DIR / "app.py")
        finally:
            if previous is None:
                sys.modules.pop("agents", None)
            else:
                sys.modules["agents"] = previous
        _cached = {
            "database": cb_database,
            "mcp_tools": cb_tools,
            "sessions": cb_sessions,
            "agents": cb_agents,
            "app": cb_app,
        }
        # Same warm-up the FastAPI startup hook does (Sheets schema + agents),
        # in the background so the page paints immediately.
        startup = getattr(cb_app, "initialize_data_layer", None)
        if startup is not None:
            asyncio.run_coroutine_threadsafe(startup(), _loop())
        return _cached


# --- one background event loop shared by every Streamlit session ---------------

_LOOP = None
_LOOP_LOCK = threading.Lock()


def _loop() -> asyncio.AbstractEventLoop:
    global _LOOP
    with _LOOP_LOCK:
        if _LOOP is None or _LOOP.is_closed():
            loop = asyncio.new_event_loop()
            threading.Thread(target=loop.run_forever, daemon=True, name="cdss-loop").start()
            _LOOP = loop
        return _LOOP


def _run_async(coro, timeout=None):
    return asyncio.run_coroutine_threadsafe(coro, _loop()).result(timeout)


_CLIENT = None


async def _asgi_client(cb: dict):
    """httpx client wired straight into the chatbot's FastAPI app."""
    global _CLIENT
    if _CLIENT is None:
        import httpx
        _CLIENT = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=cb["app"].app),
            base_url="http://cdss.local",
            timeout=None,
        )
    return _CLIENT


# --- request bridge: browser fetch() -> FastAPI app ----------------------------

_ALLOWED_PATHS = {
    "/api/health", "/api/identify", "/api/identify-doctor", "/api/intake-questions",
    "/api/intake", "/api/patient", "/api/patients", "/api/doctors", "/api/appointments",
    "/api/doctor-schedule", "/agent/chat", "/agent/appointment",
    "/agent/medication-then-appointment", "/agent/lab-report",
    "/api/translate-ui", "/api/languages",
}
_DOCTOR_ONLY_PATHS = {"/api/patients"}  # full patient list; identify-doctor handled separately
_IDENTITY_FIELDS = ("patient_id", "requester_patient_id")


def _json_response(status: int, payload: dict) -> dict:
    return {"status": status, "text": json.dumps(payload), "contentType": "application/json"}


def _authorize(path: str, sources: list, ctx: dict):
    """Return an error message if this session may not make the call."""
    if path not in _ALLOWED_PATHS:
        return "That endpoint is not available."
    if path == "/api/identify-doctor":
        if not ctx["is_doctor"]:
            return "Doctors only."
        if any(str(s.get("doctor_id", ctx["pid"])) != ctx["pid"] for s in sources):
            return "You can only sign in as yourself."
        return None
    if ctx["is_doctor"]:
        return None
    if path in _DOCTOR_ONLY_PATHS:
        return "Doctors only."
    for source in sources:
        for field in _IDENTITY_FIELDS:
            if field in source and str(source[field]) != ctx["pid"]:
                return "You can only access your own record."
    return None


async def _dispatch(cb: dict, req: dict, ctx: dict) -> dict:
    method = str(req.get("method") or "GET").upper()
    parts = urlsplit(str(req.get("url") or ""))
    path = parts.path
    query = dict(parse_qsl(parts.query))
    body = req.get("body") or None
    headers = {k: v for k, v in (req.get("headers") or {}).items() if k.lower() == "content-type"}

    sources = [query]
    kwargs = {}
    if body and body.get("kind") == "form":
        fields = {k: v for k, v in body.get("fields", [])}
        sources.append(fields)
        kwargs["data"] = fields
        kwargs["files"] = [
            (name, (filename, base64.b64decode(b64), ctype or "application/octet-stream"))
            for name, filename, ctype, b64 in body.get("files", [])
        ]
        headers.pop("content-type", None)
        headers.pop("Content-Type", None)
    elif body and body.get("kind") == "text":
        text = body.get("text") or ""
        kwargs["content"] = text.encode("utf-8")
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                sources.append(parsed)
        except ValueError:
            pass

    denied = _authorize(path, sources, ctx)
    if denied:
        return _json_response(403, {"detail": denied})

    try:
        client = await _asgi_client(cb)
        response = await client.request(
            method, path, params=query or None, headers=headers or None, **kwargs
        )
        return {
            "status": response.status_code,
            "text": response.text,
            "contentType": response.headers.get("content-type", "application/json"),
        }
    except Exception as exc:  # the app already maps its own errors to 4xx/5xx
        st.session_state.cb_last_error = f"{type(exc).__name__}: {exc}"
        return _json_response(500, {"detail": "Sorry, something went wrong. Please try again."})


def _handle_pending_request(cb: dict, key: str, ctx: dict) -> None:
    """Run the newest request the browser sent, once, before the component is drawn."""
    state = st.session_state.get(key)
    req = state.get("req") if isinstance(state, dict) else None
    if not req or req.get("id") == st.session_state.cb_last_req_id:
        return
    st.session_state.cb_last_req_id = req["id"]
    result = _run_async(_dispatch(cb, req, ctx))
    if int(result.get("status", 200)) >= 500:
        st.session_state.cb_last_error = st.session_state.get("cb_last_error") or result.get("text", "")
    st.session_state.cb_last_resp = {"id": req["id"], **result}

    # Capture chat session/context for the downloadable discussion report.
    try:
        req_url = str((req or {}).get("url") or "")
        payload = json.loads(result.get("text") or "{}")
        if isinstance(payload, dict):
            sid = payload.get("session_id")
            if sid:
                st.session_state["cb_session_id"] = str(sid)
            if req_url.startswith("/agent/chat"):
                output = payload.get("output")
                if isinstance(output, dict):
                    st.session_state["cb_last_chat_output"] = output
        # Also remember key patient/appointment context from other endpoints.
        if isinstance(payload, dict):
            st.session_state.setdefault("cb_report_context", {})
            ctx_store = st.session_state["cb_report_context"]
            if req_url.startswith("/api/identify"):
                patient = payload.get("patient")
                if isinstance(patient, dict):
                    ctx_store["patient"] = patient
            if req_url.startswith("/api/appointments"):
                appts = payload.get("appointments")
                if isinstance(appts, list):
                    ctx_store["appointments"] = appts
    except Exception:
        pass


# --- the component: index.html in an iframe + fetch shim -----------------------

_SHIM_JS = r"""
<script>
(function () {
  var realFetch = window.fetch.bind(window);
  function b64(buf) {
    var bytes = new Uint8Array(buf), chunk = 0x8000, out = '';
    for (var i = 0; i < bytes.length; i += chunk) {
      out += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return btoa(out);
  }
  async function serialize(body) {
    if (body == null) return null;
    if (typeof FormData !== 'undefined' && body instanceof FormData) {
      var fields = [], files = [];
      for (var pair of body.entries()) {
        if (typeof pair[1] === 'string') { fields.push([pair[0], pair[1]]); }
        else { files.push([pair[0], pair[1].name, pair[1].type, b64(await pair[1].arrayBuffer())]); }
      }
      return { kind: 'form', fields: fields, files: files };
    }
    return { kind: 'text', text: String(body) };
  }
  window.fetch = async function (input, init) {
    init = init || {};
    var url = typeof input === 'string' ? input : (input && input.url) || String(input);
    if (!/^\/(api|agent)\//.test(url)) return realFetch(input, init);
    var signal = init.signal;
    if (signal && signal.aborted) throw new DOMException('Aborted', 'AbortError');
    var headers = {};
    if (init.headers) {
      new Headers(init.headers).forEach(function (v, k) { headers[k] = v; });
    }
    var req = { method: init.method || 'GET', url: url, headers: headers, body: await serialize(init.body) };
    var call = window.parent.__cdssBridge(req);
    var aborted = new Promise(function (_, reject) {
      if (signal) signal.addEventListener('abort', function () {
        reject(new DOMException('Aborted', 'AbortError'));
      });
    });
    var res = await Promise.race([call, aborted]);
    return new Response(res.text, { status: res.status, headers: { 'Content-Type': res.contentType } });
  };
})();
</script>
"""

_WRAPPER_HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  html, body { margin: 0; padding: 0; background: transparent; overflow: hidden; }
  iframe { border: 0; width: 100%; display: block; }
</style></head>
<body>
<iframe id="app" title="Clinical Chatbot" allow="clipboard-write"></iframe>
<script>
(function () {
  var nonce = Math.random().toString(36).slice(2), seq = 0;
  var queue = [], inflight = null, pending = {}, mounted = false;
  var REQUEST_TIMEOUT_MS = 180000;

  function post(type, data) {
    window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type: type }, data || {}), '*');
  }
  function resize() {
    var h = 700, vh = 0;
    try { vh = window.parent.innerHeight; } catch (e) {}
    if (vh > 0) {
      /* On phones, leave room for the Streamlit header/back button instead of
         forcing a desktop-height frame. */
      var minH = vh < 700 ? 440 : 640;
      h = Math.max(minH, vh - 110);
    }
    document.getElementById('app').style.height = h + 'px';
    post('streamlit:setFrameHeight', { height: h });
  }
  function pump() {
    if (inflight || !queue.length) return;
    inflight = queue.shift();
    post('streamlit:setComponentValue', { value: { req: inflight.req }, dataType: 'json' });
    inflight.timer = setTimeout(function () { finish(inflight.req.id, null, 'The server took too long to answer.'); }, REQUEST_TIMEOUT_MS);
  }
  function finish(id, response, error) {
    var entry = pending[id];
    if (!entry) return;
    delete pending[id];
    clearTimeout(entry.timer);
    if (inflight && inflight.req.id === id) inflight = null;
    if (error) entry.reject(new Error(error)); else entry.resolve(response);
    pump();
  }
  // Called by the shim inside the chatbot page.
  window.__cdssBridge = function (req) {
    return new Promise(function (resolve, reject) {
      var id = nonce + '-' + (++seq);
      var entry = { req: Object.assign({ id: id }, req), resolve: resolve, reject: reject };
      pending[id] = entry;
      queue.push(entry);
      pump();
    });
  };
  window.addEventListener('message', function (event) {
    var msg = event.data;
    if (!msg || msg.type !== 'streamlit:render') return;
    var args = msg.args || {};
    if (!mounted) {
      mounted = true;
      var qs = new URLSearchParams();
      if (args.patient_id) qs.set('patient_id', args.patient_id);
      if (args.name) qs.set('name', args.name);
      if (args.role) qs.set('role', args.role);
      document.getElementById('app').src = 'app.html?' + qs.toString();
    }
    if (args.response && args.response.id) finish(args.response.id, args.response, null);
    resize();
  });
  try { window.parent.addEventListener('resize', resize); } catch (e) {}
  post('streamlit:componentReady', { apiVersion: 1 });
  resize();
})();
</script></body></html>
"""

_COMPONENT = None


def _build_component_dir(index_html: str) -> str:
    """Write the wrapper + patched chatbot page to a temp folder (content-addressed)."""
    app_html = index_html
    # Every call goes through Streamlit now, so give calls more headroom than the
    # standalone page's 3s/8s startup timeouts (first request also connects to Sheets).
    app_html = app_html.replace(
        "setTimeout(() => controller.abort(), timeoutMs)",
        "setTimeout(() => controller.abort(), Math.max(timeoutMs, 45000))",
    )
    head_at = app_html.lower().find("<head>")
    insert_at = head_at + len("<head>") if head_at >= 0 else 0
    app_html = app_html[:insert_at] + _SHIM_JS + app_html[insert_at:]

    digest = hashlib.sha1((app_html + _WRAPPER_HTML).encode("utf-8")).hexdigest()[:12]
    target = Path(tempfile.gettempdir()) / f"cdss_chatbot_component_{digest}"
    if not (target / "app.html").is_file():
        target.mkdir(parents=True, exist_ok=True)
        (target / "index.html").write_text(_WRAPPER_HTML, encoding="utf-8")
        (target / "app.html").write_text(app_html, encoding="utf-8")
    return str(target)


def _component():
    global _COMPONENT
    if _COMPONENT is None:
        html = (_CHATBOT_DIR / "index.html").read_text(encoding="utf-8")
        _COMPONENT = components.declare_component(
            "cdss_chatbot_bridge", path=_build_component_dir(html)
        )
    return _COMPONENT


# --- discussion report (PDF) ---------------------------------------------------

def _clean_report_text(value: object) -> str:
    text = str(value or "").replace("\r", "\n")
    # Remove common markdown markers for a cleaner PDF.
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"`(.+?)`", r"\1", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*]\s+", "- ", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _collect_discussion_report(cb: dict, session_id: str, patient_id: str) -> dict:
    report = {
        "session_id": session_id,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "patient_id": patient_id,
        "history": [],
        "context": dict(st.session_state.get("cb_report_context") or {}),
        "last_output": dict(st.session_state.get("cb_last_chat_output") or {}),
    }
    try:
        history = cb["sessions"].get_history(session_id)
        if isinstance(history, list):
            report["history"] = history
    except Exception:
        pass
    try:
        cached = cb["sessions"].get_cached_answers(session_id)
        if isinstance(cached, dict) and cached:
            report["cached_answers"] = cached
    except Exception:
        pass
    # Best-effort patient details.
    try:
        patient = cb["database"].get_patient_by_id(patient_id)
        if isinstance(patient, dict) and patient:
            report.setdefault("context", {})["patient"] = patient
    except Exception:
        pass
    return report


def _report_summary_lines(report: dict) -> list[str]:
    lines = []
    output = report.get("last_output") or {}
    route = _clean_report_text(output.get("route") or output.get("intent") or "")
    if route:
        lines.append(f"Last detected route/intent: {route}")
    specialist = _clean_report_text(output.get("specialist") or output.get("recommended_specialist") or "")
    if specialist:
        lines.append(f"Suggested specialist: {specialist}")
    urgency = _clean_report_text(output.get("urgency") or output.get("severity") or "")
    if urgency:
        lines.append(f"Urgency/severity: {urgency}")
    if not lines:
        lines.append("This report summarizes the chatbot discussion available in this session.")
    return lines


def _build_discussion_pdf(report: dict, patient_name: str) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16*mm, rightMargin=16*mm, topMargin=14*mm, bottomMargin=14*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["Normal"], fontSize=9, leading=12, textColor=colors.HexColor("#475569")))
    styles.add(ParagraphStyle(name="Cell", parent=styles["Normal"], fontSize=9, leading=12))
    styles.add(ParagraphStyle(name="CellHead", parent=styles["Normal"], fontSize=9, leading=12, textColor=colors.white, fontName="Helvetica-Bold"))

    story = []
    story.append(Paragraph("IHS Clinical Chatbot — Discussion Report", styles["Title"]))
    story.append(Paragraph("Generated from the chatbot conversation for clinical follow-up. This is not a final diagnosis.", styles["Small"]))
    story.append(Spacer(1, 4*mm))

    patient = (report.get("context") or {}).get("patient") or {}
    meta = [
        ["Patient name", _clean_report_text(patient_name) or "-"],
        ["Patient ID", _clean_report_text(report.get("patient_id")) or "-"],
        ["Session ID", _clean_report_text(report.get("session_id")) or "-"],
        ["Generated at", _clean_report_text(report.get("generated_at")) or "-"],
    ]
    if patient.get("phone"):
        meta.append(["Phone", _clean_report_text(patient.get("phone"))])
    if patient.get("gender"):
        meta.append(["Gender", _clean_report_text(patient.get("gender"))])
    mt = Table([[Paragraph(k, styles["Cell"]), Paragraph(v, styles["Cell"])] for k, v in meta], colWidths=[42*mm, 128*mm])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#f8fafc")),
        ("BOX", (0,0), (-1,-1), 0.6, colors.HexColor("#cbd5e1")),
        ("INNERGRID", (0,0), (-1,-1), 0.4, colors.HexColor("#e2e8f0")),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("PADDING", (0,0), (-1,-1), 5),
    ]))
    story.append(mt)
    story.append(Spacer(1, 5*mm))

    story.append(Paragraph("Summary", styles["Heading2"]))
    for line in _report_summary_lines(report):
        story.append(Paragraph(f"- {html_escape(line)}", styles["Normal"]))
    story.append(Spacer(1, 3*mm))

    history = report.get("history") or []
    story.append(Paragraph("Conversation", styles["Heading2"]))
    if not history:
        story.append(Paragraph("No saved conversation turns were found for this session yet. Start or continue a chat, then generate the report.", styles["Normal"]))
    else:
        rows = [[Paragraph("Role", styles["CellHead"]), Paragraph("Message", styles["CellHead"])]]
        for turn in history[-60:]:
            role = str((turn or {}).get("role") or "message").strip().title()
            content = _clean_report_text((turn or {}).get("content") or "")
            content = content[:3500] + ("..." if len(content) > 3500 else "")
            rows.append([Paragraph(html_escape(role), styles["Cell"]), Paragraph(html_escape(content).replace("\n", "<br/>"), styles["Cell"])])
        ct = Table(rows, colWidths=[28*mm, 142*mm], repeatRows=1)
        ct.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#1e3a5f")),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#f8fafc")]),
            ("BOX", (0,0), (-1,-1), 0.6, colors.HexColor("#cbd5e1")),
            ("INNERGRID", (0,0), (-1,-1), 0.35, colors.HexColor("#e2e8f0")),
            ("VALIGN", (0,0), (-1,-1), "TOP"),
            ("PADDING", (0,0), (-1,-1), 5),
        ]))
        story.append(ct)

    story.append(Spacer(1, 4*mm))
    story.append(Paragraph("Important note", styles["Heading3"]))
    story.append(Paragraph("This document is an AI-assisted discussion summary. It may be incomplete or inaccurate. A qualified doctor should review symptoms, reports, medicines, and decisions before treatment.", styles["Small"]))

    doc.build(story)
    return buf.getvalue()


def html_escape(text: str) -> str:
    return (str(text or "")
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&#39;"))


def _render_discussion_report_box() -> None:
    session_id = str(st.session_state.get("cb_session_id") or "").strip()
    if not session_id:
        # Fallback: recover session id from last captured response.
        last = st.session_state.get("cb_last_resp")
        if isinstance(last, dict):
            try:
                payload = json.loads(last.get("text") or "{}")
                if isinstance(payload, dict) and payload.get("session_id"):
                    session_id = str(payload.get("session_id")).strip()
                    st.session_state["cb_session_id"] = session_id
            except Exception:
                pass
    st.markdown("#### Discussion report")
    st.caption("Download a PDF summary of this chatbot discussion.")
    if not session_id:
        st.info("Send one chat message first. After the chat responds, this button will appear here.")
        if st.button("Refresh report button", key="cb_report_refresh"):
            st.rerun()
        return
    user = st.session_state.get("current_user", {}) or {}
    patient_id = str(user.get("user_id") or "patient-self")
    patient_name = str(user.get("full_name") or patient_id)
    try:
        cb = ensure_chatbot_ready()
        report = _collect_discussion_report(cb, session_id, patient_id)
        pdf_bytes = _build_discussion_pdf(report, patient_name)
        fname = f"ihs-chat-report-{patient_id}-{datetime.now().strftime('%Y%m%d-%H%M')}.pdf"
        st.download_button(
            "Download discussion report (PDF)",
            data=pdf_bytes,
            file_name=fname,
            mime="application/pdf",
            key=f"cb_report_dl_{session_id}",
            use_container_width=True,
        )
        turns = len(report.get("history") or [])
        st.caption(f"Session: {session_id} • Messages captured: {turns}")
    except Exception as e:
        st.warning("Could not generate the PDF report right now.")
        with st.expander("Technical details"):
            st.code(str(e))


# --- page ----------------------------------------------------------------------

def _is_doctor() -> bool:
    return str(
        st.session_state.get("current_user", {}).get("user_type", "")
    ).strip().casefold() == "doctor"


def _configured_provider_names() -> list:
    mapping = {
        "GROQ_API_KEY": "Groq",
        "CEREBRAS_API_KEY": "Cerebras",
        "GEMINI_API_KEY": "Gemini",
        "OPENROUTER_API_KEY": "OpenRouter",
    }
    names = [name for key, name in mapping.items() if os.environ.get(key)]
    if os.environ.get("OLLAMA_BASE_URL"):
        names.append("Ollama")
    return names


def _redact(text: str) -> str:
    """Remove any configured API key value from a provider error message."""
    text = str(text or "")
    for key in _LLM_ENV_KEYS:
        value = os.environ.get(key) or ""
        if key.endswith("_API_KEY") and len(value) >= 8:
            text = text.replace(value, "***")
    return text[:400]


async def _probe_providers(agents_module) -> list:
    """Send a tiny prompt to every configured provider; report status per provider."""
    import asyncio as _asyncio
    import time as _time
    agents_module._llm_chain_cache = None  # always test the current settings
    try:
        chain = agents_module._get_llm_chain()
    except Exception as exc:
        return [{"provider": "-", "model": "-", "ok": False, "detail": _redact(exc)}]
    rows = []
    for provider, llm in chain:
        model = getattr(llm, "model_name", None) or getattr(llm, "model", None) or "?"
        started = _time.time()
        try:
            reply = await _asyncio.wait_for(llm.ainvoke("Reply with the single word OK."), timeout=30)
            text = agents_module._response_text(reply).strip()
            rows.append({"provider": provider, "model": str(model), "ok": bool(text),
                         "detail": f"replied in {_time.time() - started:.1f}s: {text[:40]!r}"})
        except Exception as exc:
            rows.append({"provider": provider, "model": str(model), "ok": False,
                         "detail": f"{type(exc).__name__}: {_redact(exc)}"})
    return rows


def _render_ai_connection_check(cb: dict) -> None:
    with st.expander("🔧 AI connection check", expanded=False):
        found = {key: bool(_find_secret(key)) for key in _LLM_ENV_KEYS if key.endswith("_API_KEY")}
        st.caption(
            "Keys found in Secrets: "
            + ", ".join(f"{k.replace('_API_KEY', '').title()} {'✅' if v else '❌'}" for k, v in found.items())
            + "  ·  Models: "
            + ", ".join(f"{k}={os.environ.get(k) or 'default'}" for k in ("GROQ_MODEL", "GEMINI_MODEL", "CEREBRAS_MODEL"))
        )
        if st.button("Test AI connection", key="cb_test_ai"):
            with st.spinner("Contacting each AI provider…"):
                rows = _run_async(_probe_providers(cb["agents"]), timeout=200)
            for row in rows:
                line = f"**{row['provider']}** (`{row['model']}`): {row['detail']}"
                (st.success if row["ok"] else st.error)(line)
            if any(row["ok"] for row in rows):
                st.info("At least one provider works, so the chatbot can answer. Failing ones are skipped automatically.")


def _init_state() -> None:
    st.session_state.setdefault("cb_last_req_id", None)
    st.session_state.setdefault("cb_last_resp", None)
    st.session_state.setdefault("cb_last_error", None)


_PAGE_CSS = """
<style>
  [data-testid="stMainBlockContainer"], .block-container { padding-top: 1rem; padding-bottom: 0; max-width: 100%; }
  [data-testid="stCustomComponentV1"] iframe { border: 0; }
  @media (max-width: 768px) {
    [data-testid="stMainBlockContainer"], .block-container {
      padding-left: 0.55rem; padding-right: 0.55rem; padding-top: 0.6rem;
    }
    div[data-testid="stCustomComponentV1"] { margin: 0; }
  }
</style>
"""


def render_clinical_chatbot_page() -> None:
    _init_state()
    st.markdown(_PAGE_CSS, unsafe_allow_html=True)

    if st.button("← Back to dashboard", key="cb_back_dashboard"):
        st.session_state.active_page = "dashboard"
        st.rerun()

    try:
        cb = ensure_chatbot_ready()
    except Exception as exc:
        st.error("The chatbot backend could not be loaded.")
        st.code(str(exc))
        return

    # Pick up keys added/changed in the Secrets editor since the backend was
    # loaded; the provider chain is cached, so rebuild it when they change.
    if _ensure_cloud_env():
        cb["agents"]._llm_chain_cache = None

    if not _configured_provider_names():
        st.warning(
            "No AI provider is configured yet. In Streamlit Cloud open App settings -> Secrets and "
            "add, at the very TOP of the box (above any [section] line), for example:\n\n"
            'GROQ_API_KEY = "gsk_..."\n\nGEMINI_API_KEY = "AIza..."\n\n'
            "then click Save. (Locally, use the clinical_chatbot/.env file.) Basic responses and "
            "safety checks still work, but full AI answers need one of these keys."
        )
        st.caption(_secrets_overview())
    _render_ai_connection_check(cb)

    user = st.session_state.get("current_user", {}) or {}
    pid = str(user.get("user_id") or "patient-self")
    name = str(user.get("full_name") or pid)
    is_doctor = _is_doctor()
    ctx = {"pid": pid, "is_doctor": is_doctor}

    key = f"cb_bridge::{'doctor' if is_doctor else 'patient'}::{pid}"
    _handle_pending_request(cb, key, ctx)

    _render_discussion_report_box()

    _component()(
        patient_id=pid,
        name=name,
        role="doctor" if is_doctor else "",
        response=st.session_state.cb_last_resp,
        key=key,
        default=None,
    )

    if st.session_state.get("cb_last_error"):
        with st.expander("Technical details"):
            st.code(str(st.session_state.cb_last_error))