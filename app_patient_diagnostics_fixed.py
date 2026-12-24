import base64
import hashlib
import hmac
import html
import json
import os
import re
import sys
import threading
import subprocess
import socket
import tempfile
import urllib.parse
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st
import time
from sklearn.ensemble import RandomForestClassifier

try:  # keep the shared stylesheet importable from the runpy Cloud entry point
    from responsive_ui import inject_mobile_css
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from responsive_ui import inject_mobile_css

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# Application settings
# ---------------------------------------------------------
st.set_page_config(
    page_title="SMART Clinic",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="auto",
)

BASE_DIR = Path(__file__).resolve().parent
STARTUP_SCREEN_1 = BASE_DIR / "assets" / "startup_screen_1.png"
STARTUP_SCREEN_2 = BASE_DIR / "assets" / "startup_screen_2.png"

# Medical background used by the login screen.
BACKGROUND_IMAGE_FILE = BASE_DIR / "assets" / "medical-background.webp"
SMILE_BANNER_FILE = BASE_DIR / "assets" / "smile-ihs-hd.png"
FLIP_LOGO_FILE = BASE_DIR / "assets" / "ihs_sehatplus_flip.gif"
if FLIP_LOGO_FILE.exists():
    FLIP_LOGO_DATA = base64.b64encode(FLIP_LOGO_FILE.read_bytes()).decode("ascii")
else:
    FLIP_LOGO_DATA = ""

if BACKGROUND_IMAGE_FILE.exists():
    BACKGROUND_IMAGE_DATA = base64.b64encode(
        BACKGROUND_IMAGE_FILE.read_bytes()
    ).decode("ascii")
else:
    BACKGROUND_IMAGE_DATA = ""


def flip_logo_html(width: int = 120) -> str:
    """Centered animated IHS / Sehat Plus flip logo."""
    if not FLIP_LOGO_DATA:
        return ""
    return (
        "<div style='display:flex;justify-content:center;margin:0 0 0.35rem 0;'>"
        f"<img src='data:image/gif;base64,{FLIP_LOGO_DATA}' alt='IHS / Sehat Plus' "
        f"style='width:{int(width)}px;height:{int(width)}px;object-fit:contain;'>"
        "</div>"
    )


# Dashboard diagnosis-card icons.
BREAST_CANCER_ICON_FILE = BASE_DIR / "assets" / "breast-cancer-icon.png"
HEART_DISEASE_ICON_FILE = BASE_DIR / "assets" / "heart-disease-icon.png"
BRAIN_STROKE_ICON_FILE = BASE_DIR / "assets" / "brain-stroke-icon.png"
CLINICAL_CHATBOT_DIR = BASE_DIR / "clinical_chatbot"
AGENTIC_DIAGNOSTIC_DIR = Path(
    os.environ.get(
        "AGENTIC_DIAGNOSTIC_DIR",
        str(BASE_DIR / "general_diagnostics"),
    )
)
AGENTIC_DIAGNOSTIC_PORT = 8600
# Persistent patient medical-history storage.
# The legacy project-folder file is retained only for automatic migration.
LEGACY_MEDICAL_HISTORY_FILE = BASE_DIR / "medical_history_data.json"

if os.name == "nt":
    _history_root = Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
    MEDICAL_HISTORY_DATA_DIR = _history_root / "IHS_Sehat_Plus"
else:
    MEDICAL_HISTORY_DATA_DIR = Path.home() / ".ihs_sehat_plus"

MEDICAL_HISTORY_DATA_DIR.mkdir(parents=True, exist_ok=True)
MEDICAL_HISTORY_FILE = MEDICAL_HISTORY_DATA_DIR / "medical_history_data.json"
MEDICAL_HISTORY_LOCK = threading.Lock()

LIFE_STAGE_DATA_DIR = MEDICAL_HISTORY_DATA_DIR / "life_stage_data"
LIFE_STAGE_FILE = LIFE_STAGE_DATA_DIR / "life_stage_data.json"
LIFE_STAGE_LOCK = threading.Lock()
SERVICE_USAGE_LOCK = threading.Lock()
LAB_TEST_RESULTS_LOCK = threading.Lock()

SERVICE_USAGE_FILE = BASE_DIR / "service_usage_data.json"
LAB_TEST_RESULTS_FILE = BASE_DIR / "lab_test_results_data.json"
DOCTOR_FREE_SERVICE_LIMITS = {
    "full_diagnostics": 10,
    "heart_disease": 5,
    "brain_stroke": 5,
    "breast_cancer": 5,
    "appointment_booking": 5,
    "clinical_chatbot": 5,
}

DIAGNOSTIC_REPORTS_FILE = BASE_DIR / "diagnostic_reports_data.json"

DEFAULT_MALE_PROFILE_FILE = BASE_DIR / "assets" / "default-profile-male.png"
DEFAULT_FEMALE_PROFILE_FILE = BASE_DIR / "assets" / "default-profile-female.jpg"
DEFAULT_OTHER_PROFILE_FILE = BASE_DIR / "assets" / "default-profile-other.jpg"
PROFILE_PHOTO_DIR = BASE_DIR / "uploads" / "profile_photos"
PROFILE_PHOTO_DIR.mkdir(parents=True, exist_ok=True)
PAYMENT_RECEIPT_DIR = BASE_DIR / "uploads" / "payment_receipts"
PAYMENT_RECEIPT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------
# Agentic-Diagnostic project integration
# ---------------------------------------------------------
# Recommended folder structure:
#
# SMART-CDSS/
# ├── app.py
# ├── run_app.bat
# └── Agentic-Diagnostic/
#     ├── agents/
#     │   ├── __init__.py
#     │   └── diagnostic_agent.py
#     ├── utils/
#     │   ├── __init__.py
#     │   └── pdf_generator.py
#     └── .env
#
# You may also set DIAGNOSTIC_APP_DIR in Windows before running the app.
DIAGNOSTIC_PROJECT_CANDIDATES = [
    Path(os.environ["DIAGNOSTIC_APP_DIR"]).expanduser()
    if os.environ.get("DIAGNOSTIC_APP_DIR")
    else None,
    # The bundled diagnostics source included with this distribution.
    BASE_DIR / "general_diagnostics",
    # Backward-compatible locations used by older project layouts.
    BASE_DIR / "Agentic-Diagnostic",
    BASE_DIR / "Streamlit-VS-Code" / "Agentic-Diagnostic",
    Path(
        r"C:\Users\rfanm\OneDrive\Desktop\Smart e-Health"
        r"\Streamlit-VS-Code\Agentic-Diagnostic"
    ),
]


def find_diagnostic_project() -> Path:
    """Find the project that contains the diagnostic agent and PDF generator."""
    for candidate in DIAGNOSTIC_PROJECT_CANDIDATES:
        if candidate is None:
            continue

        candidate = candidate.resolve()
        agent_file = candidate / "agents" / "diagnostic_agent.py"
        pdf_file = candidate / "utils" / "pdf_generator.py"

        if agent_file.is_file() and pdf_file.is_file():
            return candidate

    checked = "\n".join(
        f"• {candidate}"
        for candidate in DIAGNOSTIC_PROJECT_CANDIDATES
        if candidate is not None
    )

    raise FileNotFoundError(
        "The Agentic-Diagnostic source folder could not be found.\n\n"
        "It must contain both:\n"
        "  agents\\diagnostic_agent.py\n"
        "  utils\\pdf_generator.py\n\n"
        "Checked these locations:\n"
        f"{checked}\n\n"
        "Recommended fix: place the complete Agentic-Diagnostic folder "
        "beside app.py."
    )


def configure_diagnostic_imports() -> Path:
    """Add Agentic-Diagnostic to Python's module search path."""
    project_dir = find_diagnostic_project()
    project_text = str(project_dir)

    if project_text not in sys.path:
        sys.path.insert(0, project_text)

    return project_dir
def _resolve_service_account_file() -> Path:
    """Find the Google service-account key in supported project locations.

    The desktop bundle historically shipped a second copy under
    clinical_chatbot/. If the root copy is missing after extraction, use that
    bundled copy instead of failing the whole login screen.
    """
    env_value = os.environ.get("GOOGLE_SERVICE_ACCOUNT_FILE", "").strip()
    candidates: list[Path] = []

    if env_value:
        env_path = Path(env_value).expanduser()
        if not env_path.is_absolute():
            env_path = BASE_DIR / env_path
        candidates.append(env_path)

    candidates.extend([
        BASE_DIR / "service_account.json",
        BASE_DIR / "clinical_chatbot" / "service_account.json",
    ])

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    # Return the normal root path so any eventual error message remains clear.
    return BASE_DIR / "service_account.json"


SERVICE_ACCOUNT_FILE = _resolve_service_account_file()
GOOGLE_CONFIG_FILE = BASE_DIR / "google_config.json"


def _credential_payloads() -> dict[str, object]:
    """Collect the Google credentials from Streamlit secrets (any supported
    shape) or from process environment variables. Returns filename -> payload."""
    try:
        secrets = getattr(st, "secrets", None) or {}
    except Exception:
        secrets = {}

    payloads: dict[str, object] = {}

    disk = _secrets_from_disk_toml()
    disk_sa = disk.get("service_account")
    if isinstance(disk_sa, dict):
        payloads.setdefault("service_account.json", disk_sa)
    disk_gc = disk.get("google_config")
    if isinstance(disk_gc, dict):
        payloads.setdefault("google_config.json", disk_gc)

    def _coerce(value: object) -> dict | None:
        if value is None:
            return None
        try:
            return dict(value)
        except Exception:
            return None

    service_account = _coerce(secrets.get("service_account"))
    if service_account:
        payloads.setdefault("service_account.json", service_account)
    google_config = _coerce(secrets.get("google_config"))
    if google_config:
        payloads.setdefault("google_config.json", google_config)

    # Environment-variable / plain-string fallback. Both process environment
    # variables and TOML-scalar secrets are accepted so the operator never has
    # to hand-convert the JSON into nested sections.
    env_service_account = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON", "") or ""
    plain_secret_account = secrets.get("GOOGLE_SERVICE_ACCOUNT_JSON")
    if isinstance(plain_secret_account, str):
        env_service_account = env_service_account or plain_secret_account
    if env_service_account:
        payloads.setdefault("service_account.json", env_service_account)

    env_google_config = os.environ.get("GOOGLE_CONFIG_JSON", "") or ""
    plain_secret_config = secrets.get("GOOGLE_CONFIG_JSON")
    if isinstance(plain_secret_config, str):
        env_google_config = env_google_config or plain_secret_config
    if env_google_config:
        payloads.setdefault("google_config.json", env_google_config)

    return payloads


def _secrets_from_disk_toml() -> dict:
    """Read the Streamlit secrets file directly and parse it as TOML.

    Streamlit Cloud stores the secrets the operator pastes into the dashboard
    at ``~/.streamlit/secrets.toml`` inside the container's writable home
    directory. Reading that file with tomllib avoids every quirk of the
    ``st.secrets`` proxy object (which does not behave like a plain dict for
    nested sections in every Streamlit version).
    """
    try:
        import tomllib  # type: ignore[import-not-found]  # Python 3.11+
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ImportError:
            return {}
    try:
        path = Path.home() / ".streamlit" / "secrets.toml"
        if not path.exists():
            return {}
        with path.open("rb") as handle:
            data = tomllib.load(handle)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _normalize_service_account_info(info: dict) -> dict:
    """Fix common private-key formatting issues from secrets/file pastes."""
    normalized = dict(info)
    pk = normalized.get("private_key")
    if isinstance(pk, str):
        # Literal backslash-n sequences (common when pasted into env/secrets).
        if "\\n" in pk:
            pk = pk.replace("\\n", "\n")
        pk = pk.replace("\r\n", "\n").replace("\r", "\n").strip()
        # Some deployments flatten PEM newlines into spaces.
        if "-----BEGIN" in pk and "\n" not in pk:
            header = "-----BEGIN PRIVATE KEY-----"
            footer = "-----END PRIVATE KEY-----"
            if header in pk and footer in pk:
                body = pk.split(header, 1)[1].split(footer, 1)[0].strip()
                body = "".join(body.split())  # remove all whitespace
                if body:
                    wrapped = "\n".join(body[i:i+64] for i in range(0, len(body), 64))
                    pk = f"{header}\n{wrapped}\n{footer}\n"
        normalized["private_key"] = pk
    return normalized


def _cloud_service_account_info() -> dict | None:
    """Return an in-memory Google service-account dict taken from Streamlit
    secrets or the environment, without touching the filesystem.

    This is what makes the hosted build work: Streamlit Community Cloud runs a
    read-only app folder, so a secret-backed dict (pasted in the secrets editor)
    is converted straight into google.auth credentials.
    """
    disk = _secrets_from_disk_toml()
    sa = disk.get("service_account")
    if isinstance(sa, dict) and sa.get("client_email") and sa.get("private_key"):
        return _normalize_service_account_info(sa)

    try:
        secrets = getattr(st, "secrets", None) or {}
    except Exception:
        secrets = {}

    sa = secrets.get("service_account")
    if sa:
        try:
            sa = dict(sa)
        except Exception:
            sa = None
        if isinstance(sa, dict) and sa.get("client_email") and sa.get("private_key"):
            return _normalize_service_account_info(sa)

    candidates: list[object] = []
    plain_secret = secrets.get("GOOGLE_SERVICE_ACCOUNT_JSON")
    if isinstance(plain_secret, str) and plain_secret.strip():
        candidates.append(plain_secret)
    env_payload = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON", "")
    if env_payload.strip():
        candidates.append(env_payload)

    for candidate in candidates:
        info = candidate
        if isinstance(info, str):
            try:
                info = json.loads(info)
            except (json.JSONDecodeError, TypeError):
                continue
        if isinstance(info, dict) and info.get("client_email") and info.get("private_key"):
            return _normalize_service_account_info(info)
    return None


def _materialize_cloud_files() -> None:
    """
    Streamlit Community Cloud has no persistent disk and has a read-only app
    directory, and this repository keeps the Google credentials out of git.
    When the app runs on the cloud the operator pastes those files into the
    Streamlit secrets editor. Materialize them into a writable location here so
    the Google Sheets login keeps working unchanged.

    The desktop edition is unaffected: when the files already exist locally,
    this function does nothing.
    """
    temp_dir = Path(tempfile.gettempdir())
    for file_name, payload in _credential_payloads().items():
        base_path = BASE_DIR / file_name
        if base_path.exists():
            continue
        text = payload if isinstance(payload, str) else json.dumps(payload, indent=2)

        bound_path = base_path
        try:
            base_path.parent.mkdir(parents=True, exist_ok=True)
            base_path.write_text(text, encoding="utf-8")
        except OSError:
            # Read-only application folder (Streamlit Community Cloud): fall
            # back to the container temp directory, which is always writable.
            bound_path = temp_dir / file_name
            try:
                bound_path.write_text(text, encoding="utf-8")
            except OSError:
                continue

        if file_name == "service_account.json":
            globals()["SERVICE_ACCOUNT_FILE"] = bound_path
            os.environ["GOOGLE_SERVICE_ACCOUNT_FILE"] = str(bound_path)
        else:
            globals()["GOOGLE_CONFIG_FILE"] = bound_path


_materialize_cloud_files()

# Hosted (Streamlit Cloud) mode: some pages spawn local companion servers and
# embed them with iframes to 127.0.0.1. That cannot work in a hosted build, so
# those pages show a clear notice instead. Set app.cloud=true in Streamlit
# secrets (or the CLOUD_DEPLOY env variable) to enable this behaviour.
def _read_cloud_deploy_flag() -> bool:
    """Detect Streamlit Cloud deployment without raising when no secrets.toml exists."""
    if os.environ.get("CLOUD_DEPLOY", "").strip().lower() in {"1", "true", "yes", "on"}:
        return True
    try:
        secrets = getattr(st, "secrets", None)
        if secrets is not None:
            app = secrets.get("app") or {}
            return bool(app.get("cloud", False))
    except Exception:
        pass
    return False


CLOUD_DEPLOY = _read_cloud_deploy_flag()


# Supplied Heart Disease Diagnosis model and dataset.
HEART_DISEASE_DATA_FILE = (
    BASE_DIR / "heart_disease" / "cleaned_merged_heart_dataset.csv"
)
HEART_DISEASE_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalachh", "exang", "oldpeak", "slope", "ca", "thal",
]


@st.cache_resource(show_spinner="Preparing the heart disease model...")
def load_heart_disease_model():
    """Train and cache the supplied Random Forest heart-disease model."""
    dataset = pd.read_csv(HEART_DISEASE_DATA_FILE)
    missing = [
        column for column in HEART_DISEASE_FEATURES + ["target"]
        if column not in dataset.columns
    ]
    if missing:
        raise ValueError(
            "Heart disease dataset is missing required columns: "
            + ", ".join(missing)
        )

    features = dataset[HEART_DISEASE_FEATURES]
    target = dataset["target"]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=42,
        stratify=target,
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(x_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(x_test))
    return model, accuracy


def generate_heart_clinical_summary(
    patient_data: dict[str, float],
    risk_probability: float,
) -> str:
    """Generate the template-based clinical summary supplied with the HDD model."""
    age = int(patient_data.get("age", 0))
    sex = "Male" if int(patient_data.get("sex", 0)) == 1 else "Female"
    bp = int(patient_data.get("trestbps", 0))
    chol = int(patient_data.get("chol", 0))
    heart_rate = int(patient_data.get("thalachh", 0))
    st_depression = float(patient_data.get("oldpeak", 0))
    exercise_angina = int(patient_data.get("exang", 0)) == 1
    major_vessels = int(patient_data.get("ca", 0))

    if risk_probability > 70:
        risk_category = "HIGH RISK"
        urgency = "immediate further clinical evaluation"
    elif risk_probability > 40:
        risk_category = "MODERATE RISK"
        urgency = "follow-up testing is recommended"
    else:
        risk_category = "LOW RISK"
        urgency = "continue routine monitoring"

    risk_factors = []
    if bp > 140:
        risk_factors.append("elevated resting blood pressure")
    if chol > 240:
        risk_factors.append("high cholesterol")
    if st_depression > 1.0:
        risk_factors.append("significant ST depression")
    if major_vessels > 1:
        risk_factors.append(f"multiple vessel involvement ({major_vessels})")
    if exercise_angina:
        risk_factors.append("exercise-induced angina")
    if heart_rate < 60:
        risk_factors.append("low maximum heart rate")

    findings = (
        "Key findings include " + ", ".join(risk_factors) + "."
        if risk_factors
        else "The entered measurements contain no additional rule-based warning flags."
    )
    return (
        f"{age}-year-old {sex} with a {risk_category} model profile "
        f"({risk_probability:.1f}% estimated probability). {findings} "
        f"Recommendation: {urgency}. This result supports, but does not replace, "
        "assessment by a qualified clinician."
    )


# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
        /* Main page background */
        .stApp,
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(
                135deg,
                #f4f7fb 0%,
                #eef3ff 100%
            );
        }

        .main .block-container {
            max-width: 1320px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        /* Make normal Streamlit text dark and visible */
        .stApp h1,
        .stApp h2,
        .stApp h3,
        .stApp h4,
        .stApp h5,
        .stApp h6,
        .stApp p,
        .stApp label,
        .stApp li,
        .stApp span,
        .stApp div[data-testid="stMarkdownContainer"],
        .stApp div[data-testid="stText"],
        .stApp div[data-testid="stMetricLabel"],
        .stApp div[data-testid="stMetricValue"],
        .stApp div[data-testid="stMetricDelta"],
        .stApp div[data-testid="stCaptionContainer"] {
            color: #0f172a;
        }

        /* Sentence text and section headings */
        div[data-testid="stMarkdownContainer"] p,
        div[data-testid="stMarkdownContainer"] strong {
            color: #0f172a !important;
        }

        /* Input boxes */
        .stTextInput input,
        .stTextArea textarea {
            background-color: #ffffff !important;
            color: #0f172a !important;
            border: 1px solid #cbd5e1 !important;
        }

        .stTextInput input::placeholder,
        .stTextArea textarea::placeholder {
            color: #64748b !important;
            opacity: 1 !important;
        }

        /* Input labels */
        div[data-testid="stTextInput"] label,
        div[data-testid="stTextArea"] label {
            color: #0f172a !important;
            font-weight: 600;
        }

        /* Metric score */
        div[data-testid="stMetric"] {
            background-color: #ffffff;
            border: 1px solid #dbe4f0;
            border-radius: 14px;
            padding: 1rem;
        }

        div[data-testid="stMetricLabel"] p {
            color: #475569 !important;
        }

        div[data-testid="stMetricValue"] {
            color: #0f172a !important;
        }

        /* Expander text */
        details,
        details summary,
        details p,
        details li {
            color: #0f172a !important;
        }

        /* Hero section */
        .hero-box {
            padding: 2.35rem 2.5rem;
            border-radius: 24px;
            background: linear-gradient(120deg, rgba(219, 234, 254, 0.96), rgba(239, 246, 255, 0.96));
            border: 1px solid rgba(147, 197, 253, 0.30);
            margin-bottom: 1.75rem;
            box-shadow: 0 12px 30px rgba(59, 130, 246, 0.10);
        }

        .hero-box h1 {
            margin: 0;
            font-size: 2.25rem;
            color: #0f172a !important;
        }

        .hero-box p {
            margin: 0.8rem 0 0 0;
            color: #334155 !important;
            font-size: 1.05rem;
        }


        /* Dashboard welcome bar only */
        .welcome-hero {
            position: relative;
            overflow: hidden;
            padding: 2rem;
            border-radius: 28px;
            background: linear-gradient(120deg, #eef4ff 0%, #dce8ff 52%, #c7d8ff 100%);
            border: 1px solid rgba(96, 165, 250, 0.22);
            margin-bottom: 1.5rem;
            box-shadow: 0 14px 34px rgba(59, 130, 246, 0.13);
        }

        .welcome-hero::after {
            content: "";
            position: absolute;
            width: 240px;
            height: 240px;
            right: -90px;
            top: -115px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(167, 139, 250, 0.28), rgba(96, 165, 250, 0));
            pointer-events: none;
        }

        .welcome-hero h1 {
            position: relative;
            z-index: 1;
            margin: 0;
            font-size: 2.25rem;
            color: #17346f !important;
        }

        .welcome-hero p {
            position: relative;
            z-index: 1;
            margin: 0.65rem 0 0 0;
            color: #4b648c !important;
            font-size: 1.05rem;
        }

        @media (max-width: 760px) {
            .welcome-hero {
                padding: 1.5rem;
                border-radius: 22px;
            }

            .welcome-hero h1 {
                font-size: 1.8rem;
            }
        }

        /* Patient search page */
        .patient-search-hero {
            position: relative;
            overflow: hidden;
            padding: 2.2rem;
            border-radius: 26px;
            background: linear-gradient(120deg, #dbeafe 0%, #e0e7ff 48%, #fae8ff 100%);
            border: 1px solid rgba(99, 102, 241, 0.18);
            margin-bottom: 1.25rem;
            box-shadow: 0 14px 35px rgba(99, 102, 241, 0.14);
        }

        .patient-search-hero::after {
            content: "";
            position: absolute;
            width: 210px;
            height: 210px;
            right: -65px;
            top: -85px;
            border-radius: 50%;
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.28), rgba(168, 85, 247, 0.22));
        }

        .patient-search-hero h1 {
            position: relative;
            z-index: 1;
            margin: 0;
            font-size: 2.25rem;
            color: #1e3a8a !important;
        }

        .patient-search-hero p {
            position: relative;
            z-index: 1;
            margin: 0.7rem 0 0 0;
            color: #475569 !important;
            font-size: 1.05rem;
        }

        .search-tip-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
            margin: 0.25rem 0 1.25rem 0;
        }

        .search-tip-card {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            color: #0f172a;
            font-weight: 600;
            box-shadow: 0 7px 20px rgba(15, 23, 42, 0.06);
        }

        .search-tip-card small {
            display: block;
            margin-top: 0.25rem;
            color: #64748b;
            font-weight: 400;
        }

        .tip-blue { background: linear-gradient(135deg, #eff6ff, #dbeafe); border: 1px solid #bfdbfe; }
        .tip-pink { background: linear-gradient(135deg, #fdf2f8, #fae8ff); border: 1px solid #f5d0fe; }
        .tip-green { background: linear-gradient(135deg, #ecfdf5, #d1fae5); border: 1px solid #a7f3d0; }

        div[data-testid="stForm"] {
            background: linear-gradient(145deg, rgba(255,255,255,0.96), rgba(248,250,252,0.94));
            border: 1px solid #dbeafe;
            border-radius: 22px;
            padding: 1.2rem 1.2rem 0.35rem 1.2rem;
            box-shadow: 0 12px 30px rgba(59, 130, 246, 0.08);
        }

        @media (max-width: 760px) {
            .search-tip-grid { grid-template-columns: 1fr; }
            .patient-search-hero { padding: 1.5rem; }
            .patient-search-hero h1 { font-size: 1.8rem; }
        }

        /* Login page */
        .login-title {
            text-align: center;
            margin-top: 0.5rem;
            color: #0f172a !important;
        }

        .login-subtitle {
            text-align: center;
            color: #64748b !important;
            margin-bottom: 1.5rem;
        }

        /* Dashboard cards */
        .tool-card {
            height: 220px !important;
            min-height: 220px !important;
            max-height: 220px !important;
            box-sizing: border-box !important;
            padding: 1.35rem !important;
            border-radius: 20px;
            background: #ffffff;
            border: 1px solid #dbe4f0;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.07);
            margin-bottom: 0.8rem;
            display: flex !important;
            flex-direction: column !important;
            overflow: hidden;
        }

        .tool-icon {
            height: 3.25rem !important;
            min-height: 3.25rem !important;
            font-size: 2rem;
            line-height: 1;
            margin-bottom: 0.55rem;
            display: flex;
            align-items: center;
        }

        .tool-icon img {
            width: 3.25rem !important;
            height: 3.25rem !important;
            max-width: 3.25rem !important;
            max-height: 3.25rem !important;
            object-fit: contain;
            display: block;
            image-rendering: auto;
        }

        .tool-title {
            font-size: 1.18rem;
            font-weight: 700;
            color: #0f172a !important;
            margin-bottom: 0.4rem;
        }

        .tool-text {
            color: #64748b !important;
            line-height: 1.5;
            min-height: 3rem;
        }

        .status-ready {
            align-self: flex-start;
            display: inline-block;
            margin-top: auto;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            background: #dcfce7;
            color: #166534 !important;
            font-size: 0.82rem;
            font-weight: 700;
        }

        .status-soon {
            align-self: flex-start;
            display: inline-block;
            margin-top: auto;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            background: #f1f5f9;
            color: #475569 !important;
            font-size: 0.82rem;
            font-weight: 700;
        }

        /* Login form */
        div[data-testid="stForm"] {
            background: #ffffff;
            padding: 1.4rem;
            border: 1px solid #dbe4f0;
            border-radius: 20px;
            box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
        }

        /* Buttons: gray background with clearly visible text */
        div.stButton > button,
        div[data-testid="stFormSubmitButton"] > button {
            background-color: #64748b !important;
            color: #ffffff !important;
            border: 1px solid #64748b !important;
            border-radius: 12px;
            font-weight: 700;
        }

        div.stButton > button p,
        div[data-testid="stFormSubmitButton"] > button p {
            color: #ffffff !important;
        }

        div.stButton > button:hover,
        div[data-testid="stFormSubmitButton"] > button:hover {
            background-color: #475569 !important;
            border-color: #475569 !important;
            color: #ffffff !important;
        }

        /* Disabled dashboard buttons */
        div.stButton > button:disabled {
            background-color: #cbd5e1 !important;
            border-color: #cbd5e1 !important;
            color: #475569 !important;
            opacity: 1 !important;
        }

        div.stButton > button:disabled p {
            color: #475569 !important;
        }

        /* Password visibility button */
        div[data-testid="stTextInput"] button {
            background-color: #e2e8f0 !important;
            color: #334155 !important;
            border: 1px solid #cbd5e1 !important;
        }

        div[data-testid="stTextInput"] button svg {
            fill: #334155 !important;
            color: #334155 !important;
        }

        /* General diagnostics page */
        div[data-testid="stAlert"] {
            border-radius: 16px !important;
            border: 1px solid rgba(148, 163, 184, 0.16) !important;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.04);
            padding: 0.35rem 0.6rem !important;
        }

        div[data-testid="stAlert"] p {
            color: #0f172a !important;
        }

        div[data-testid="stCaptionContainer"] {
            background: rgba(239, 246, 255, 0.92);
            border: 1px solid rgba(147, 197, 253, 0.28);
            border-radius: 16px;
            padding: 1rem 1.2rem;
            margin: 0.75rem 0 1rem 0;
            box-shadow: 0 8px 22px rgba(59, 130, 246, 0.05);
        }

        div[data-testid="stCodeBlock"] {
            border-radius: 16px !important;
            overflow: hidden;
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.10);
        }

        .stButton > button {
            border-radius: 12px !important;
        }
    
        /* White dropdown controls and menus */
        div[data-baseweb="select"] > div {
            background: #ffffff !important;
            color: #0f172a !important;
            border: 1px solid #334155 !important;
            border-radius: 10px !important;
        }

        div[data-baseweb="select"] input,
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] svg {
            color: #0f172a !important;
            fill: #0f172a !important;
        }

        div[role="listbox"],
        ul[role="listbox"],
        div[data-baseweb="popover"] > div {
            background: #ffffff !important;
            color: #0f172a !important;
        }

        li[role="option"],
        div[role="option"] {
            background: #ffffff !important;
            color: #0f172a !important;
        }

        li[role="option"]:hover,
        div[role="option"]:hover,
        li[role="option"][aria-selected="true"],
        div[role="option"][aria-selected="true"] {
            background: #f1f5f9 !important;
            color: #0f172a !important;
        }


        /* Force every User type dropdown and opened option panel to white */
        .stSelectbox div[data-baseweb="select"] > div,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        [data-baseweb="select"] > div {
            background-color: #ffffff !important;
            background-image: none !important;
            color: #0f172a !important;
            border-color: #334155 !important;
            box-shadow: none !important;
        }

        .stSelectbox [data-baseweb="select"] *,
        div[data-testid="stSelectbox"] [data-baseweb="select"] * {
            color: #0f172a !important;
            fill: #0f172a !important;
        }

        body > div[data-baseweb="popover"],
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        div[data-baseweb="menu"],
        div[data-baseweb="menu"] > div,
        [role="listbox"] {
            background-color: #ffffff !important;
            background-image: none !important;
            color: #0f172a !important;
        }

        [role="option"] {
            background-color: #ffffff !important;
            color: #0f172a !important;
        }

        [role="option"]:hover,
        [role="option"][aria-selected="true"] {
            background-color: #eef2f7 !important;
            color: #0f172a !important;
        }


        /* White user-type dropdown matching the reference design */
        div[data-baseweb="select"] > div {
            background: #ffffff !important;
            color: #0f172a !important;
            border: 1px solid #d7dee8 !important;
            border-radius: 16px !important;
            min-height: 64px !important;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.08) !important;
        }

        div[data-baseweb="select"] > div:hover,
        div[data-baseweb="select"] > div:focus-within {
            background: #ffffff !important;
            border-color: #c4cfdd !important;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.10) !important;
        }

        div[data-baseweb="select"] span,
        div[data-baseweb="select"] input {
            color: #0f172a !important;
        }

        div[data-baseweb="select"] svg {
            fill: #0f172a !important;
            color: #0f172a !important;
        }

        div[role="listbox"],
        ul[role="listbox"],
        div[data-baseweb="popover"] > div {
            background: #ffffff !important;
            color: #0f172a !important;
            border: 1px solid #d7dee8 !important;
            border-radius: 14px !important;
            box-shadow: 0 14px 34px rgba(15, 23, 42, 0.14) !important;
        }

        li[role="option"],
        div[role="option"] {
            background: #ffffff !important;
            color: #0f172a !important;
        }

        li[role="option"]:hover,
        div[role="option"]:hover,
        li[aria-selected="true"],
        div[aria-selected="true"] {
            background: #f1f5f9 !important;
            color: #0f172a !important;
        }

    
        /* FINAL LOGIN SELECTBOX FIX; compatible with current Streamlit/BaseWeb */
        div[data-testid="stSelectbox"] {
            width: 100% !important;
        }

        div[data-testid="stSelectbox"] div[data-baseweb="select"],
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        .stSelectbox div[data-baseweb="select"],
        .stSelectbox div[data-baseweb="select"] > div {
            background-color: #ffffff !important;
            background-image: none !important;
            color: #0f172a !important;
            border-color: #d5dde8 !important;
        }

        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        .stSelectbox div[data-baseweb="select"] > div {
            min-height: 64px !important;
            padding-left: 0.75rem !important;
            border: 1px solid #d5dde8 !important;
            border-radius: 16px !important;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.08) !important;
        }

        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within,
        .stSelectbox div[data-baseweb="select"] > div:hover,
        .stSelectbox div[data-baseweb="select"] > div:focus-within {
            background-color: #ffffff !important;
            border-color: #c5cfdb !important;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.10) !important;
        }

        div[data-testid="stSelectbox"] div[data-baseweb="select"] *,
        .stSelectbox div[data-baseweb="select"] * {
            color: #0f172a !important;
            -webkit-text-fill-color: #0f172a !important;
        }

        div[data-testid="stSelectbox"] svg,
        .stSelectbox svg {
            color: #0f172a !important;
            fill: #0f172a !important;
        }

        /* Dropdown menu is mounted elsewhere in the page, so target it globally. */
        body div[data-baseweb="popover"],
        body div[data-baseweb="popover"] > div,
        body div[data-baseweb="menu"],
        body div[data-baseweb="menu"] > div,
        body ul[role="listbox"],
        body div[role="listbox"] {
            background-color: #ffffff !important;
            background-image: none !important;
            color: #0f172a !important;
            border-color: #d5dde8 !important;
        }

        body li[role="option"],
        body div[role="option"] {
            background-color: #ffffff !important;
            color: #0f172a !important;
            -webkit-text-fill-color: #0f172a !important;
        }

        body li[role="option"]:hover,
        body div[role="option"]:hover,
        body li[role="option"][aria-selected="true"],
        body div[role="option"][aria-selected="true"] {
            background-color: #f1f5f9 !important;
            color: #0f172a !important;
        }


        /* Login form V3: User type, username and password share one card */
        div[data-testid="stForm"] {
            background: #ffffff !important;
            border: 1px solid #dbe4f0 !important;
            border-radius: 22px !important;
            padding: 1.5rem 1.5rem 0.8rem 1.5rem !important;
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.10) !important;
        }

        div[data-testid="stForm"] div[data-testid="stSelectbox"] {
            margin-top: 0 !important;
            margin-bottom: 0.8rem !important;
        }


        /* FINAL AUTH LAYOUT FIX */
        div[data-testid="stForm"] {
            background: rgba(255, 255, 255, 0.97) !important;
            border: 1px solid rgba(219, 228, 240, 0.98) !important;
            border-radius: 32px !important;
            padding: 2rem 2.4rem 1.4rem 2.4rem !important;
            box-shadow: 0 18px 45px rgba(15, 23, 42, 0.14) !important;
            overflow: visible !important;
        }

        div[data-testid="stForm"] div[data-testid="stSelectbox"] {
            margin-bottom: 1.1rem !important;
        }

        div[data-testid="stForm"] div[data-testid="stTextInput"] {
            margin-bottom: 0.65rem !important;
        }

        div[data-testid="stForm"] div[data-baseweb="input"] {
            background: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 12px !important;
            min-height: 58px !important;
            overflow: hidden !important;
            box-shadow: none !important;
        }

        div[data-testid="stForm"] div[data-baseweb="input"]:focus-within {
            border-color: #94a3b8 !important;
            box-shadow: 0 0 0 1px #94a3b8 !important;
        }

        div[data-testid="stForm"] div[data-baseweb="input"] input {
            background: #ffffff !important;
            border: 0 !important;
            color: #0f172a !important;
            min-height: 56px !important;
            padding-left: 1rem !important;
            -webkit-text-fill-color: #0f172a !important;
        }

        div[data-testid="stForm"] div[data-baseweb="input"] input::placeholder {
            color: #64748b !important;
            opacity: 1 !important;
            -webkit-text-fill-color: #64748b !important;
        }

        div[data-testid="stForm"] div[data-baseweb="select"] > div {
            background: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 12px !important;
            min-height: 58px !important;
            box-shadow: none !important;
        }

        div[data-testid="stForm"] label,
        div[data-testid="stForm"] label p {
            color: #0f172a !important;
            font-weight: 500 !important;
        }

        div[data-testid="stFormSubmitButton"] > button {
            min-height: 62px !important;
            border-radius: 16px !important;
            margin-top: 0.4rem !important;
        }

        @media (max-width: 760px) {
            div[data-testid="stForm"] {
                padding: 1.4rem 1.2rem 1rem 1.2rem !important;
                border-radius: 24px !important;
            }
        }


        /* SMILE banner directly below login/signup panel */
        .login-smile-banner {
            width: 100%;
            margin: 18px auto 12px auto;
            padding: 10px 14px;
            background: rgba(255, 255, 255, 0.96);
            border-radius: 18px;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.10);
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .login-smile-banner img {
            display: block;
            width: 100%;
            max-width: 680px;
            height: auto;
            object-fit: contain;
        }

        /* Right-side standalone module menu on the login page */
        .module-menu-heading {
            font-size: 1.15rem;
            font-weight: 800;
            color: #0f172a !important;
            margin: 0 0 0.2rem 0;
            text-align: center;
        }

        .module-menu-subtitle {
            font-size: 0.82rem;
            color: #64748b !important;
            margin: 0 0 0.85rem 0;
            text-align: center;
        }

        .module-menu-selected {
            margin-top: 0.7rem;
            padding: 0.7rem 0.8rem;
            border-radius: 12px;
            background: rgba(239,246,255,0.95);
            border: 1px solid #bfdbfe;
            color: #1e3a8a !important;
            font-size: 0.85rem;
            font-weight: 700;
            text-align: center;
        }

        /* IHS Solutions Menu colors only; no other UI is changed */
        div[data-testid="stVerticalBlock"]:has(.ihs-menu-marker) div[data-testid="stButton"] button {
            color: #172033 !important;
            border-color: rgba(71, 85, 105, 0.16) !important;
            font-weight: 700 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.ihs-menu-marker) div[data-testid="stButton"] button p {
            color: #172033 !important;
            font-weight: 700 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-1):not(:has(.menu-color-2))
        div[data-testid="stButton"] > button {
            background-color: #EEF2F1 !important;
            background: #EEF2F1 !important;
            color: #172033 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-1):not(:has(.menu-color-2))
        div[data-testid="stButton"] > button:hover {
            background-color: #EEF2F1 !important;
            background: #EEF2F1 !important;
            filter: brightness(0.97);
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-2):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button {
            background-color: #D9C6B8 !important;
            background: #D9C6B8 !important;
            color: #172033 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-2):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button:hover {
            background-color: #D9C6B8 !important;
            background: #D9C6B8 !important;
            filter: brightness(0.97);
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-3):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button {
            background-color: #F1DED0 !important;
            background: #F1DED0 !important;
            color: #172033 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-3):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button:hover {
            background-color: #F1DED0 !important;
            background: #F1DED0 !important;
            filter: brightness(0.97);
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-4):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button {
            background-color: #F2B2A9 !important;
            background: #F2B2A9 !important;
            color: #172033 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-4):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button:hover {
            background-color: #F2B2A9 !important;
            background: #F2B2A9 !important;
            filter: brightness(0.97);
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-5):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button {
            background-color: #F2A19E !important;
            background: #F2A19E !important;
            color: #172033 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-5):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button:hover {
            background-color: #F2A19E !important;
            background: #F2A19E !important;
            filter: brightness(0.97);
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-6):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button {
            background-color: #EEF2F1 !important;
            background: #EEF2F1 !important;
            color: #172033 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-6):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button:hover {
            background-color: #EEF2F1 !important;
            background: #EEF2F1 !important;
            filter: brightness(0.97);
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-7):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button {
            background-color: #D9C6B8 !important;
            background: #D9C6B8 !important;
            color: #172033 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-7):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button:hover {
            background-color: #D9C6B8 !important;
            background: #D9C6B8 !important;
            filter: brightness(0.97);
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-8):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button {
            background-color: #F1DED0 !important;
            background: #F1DED0 !important;
            color: #172033 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-8):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button:hover {
            background-color: #F1DED0 !important;
            background: #F1DED0 !important;
            filter: brightness(0.97);
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-9):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button {
            background-color: #F2B2A9 !important;
            background: #F2B2A9 !important;
            color: #172033 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-9):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button:hover {
            background-color: #F2B2A9 !important;
            background: #F2B2A9 !important;
            filter: brightness(0.97);
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-10):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button {
            background-color: #F2A19E !important;
            background: #F2A19E !important;
            color: #172033 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-10):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button:hover {
            background-color: #F2A19E !important;
            background: #F2A19E !important;
            filter: brightness(0.97);
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-11):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button {
            background-color: #EEF2F1 !important;
            background: #EEF2F1 !important;
            color: #172033 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-11):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button:hover {
            background-color: #EEF2F1 !important;
            background: #EEF2F1 !important;
            filter: brightness(0.97);
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-12):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button {
            background-color: #D9C6B8 !important;
            background: #D9C6B8 !important;
            color: #172033 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-12):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button:hover {
            background-color: #D9C6B8 !important;
            background: #D9C6B8 !important;
            filter: brightness(0.97);
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-13):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button {
            background-color: #F1DED0 !important;
            background: #F1DED0 !important;
            color: #172033 !important;
        }

        div[data-testid="stVerticalBlock"]:has(.menu-color-13):not(:has(.menu-color-1))
        div[data-testid="stButton"] > button:hover {
            background-color: #F1DED0 !important;
            background: #F1DED0 !important;
            filter: brightness(0.97);
        }
</style>
    """,
    unsafe_allow_html=True,
)

# Responsive (mobile/tablet) layout layer. Media queries only, so the desktop
# layout is unchanged.
inject_mobile_css()

# Highly visible medical background for the authentication page.
if BACKGROUND_IMAGE_DATA:
    st.markdown(
        f"""
        <style>
            .stApp,
            [data-testid="stAppViewContainer"] {{
                background-image:
                    linear-gradient(
                        rgba(255, 255, 255, 0.68),
                        rgba(248, 251, 255, 0.68)
                    ),
                    url("data:image/webp;base64,{BACKGROUND_IMAGE_DATA}") !important;
                background-size: 800px 800px !important;
                background-repeat: repeat !important;
                background-position: center top !important;
                background-attachment: fixed !important;
            }}

            [data-testid="stHeader"] {{
                background: rgba(11, 18, 32, 0.96) !important;
            }}

            .main .block-container {{
                padding-top: 3.25rem;
            }}

            .login-title {{
                font-size: 2.45rem !important;
                font-weight: 800 !important;
                letter-spacing: 0.01em;
                color: #111827 !important;
                text-shadow: 0 1px 2px rgba(255, 255, 255, 0.85);
            }}

            .login-subtitle {{
                color: #1f2937 !important;
                font-weight: 500;
                text-shadow: 0 1px 2px rgba(255, 255, 255, 0.9);
            }}

            div[data-testid="stForm"] {{
                background: rgba(255, 255, 255, 0.94) !important;
                border: 1px solid rgba(255, 255, 255, 0.95) !important;
                box-shadow: 0 14px 38px rgba(15, 23, 42, 0.16) !important;
                backdrop-filter: blur(7px);
                -webkit-backdrop-filter: blur(7px);
            }}

            div[data-baseweb="tab-list"] {{
                background: rgba(255, 255, 255, 0.70);
                border-radius: 12px;
                padding: 0.15rem 0.35rem;
                backdrop-filter: blur(4px);
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------
# Session state
# ---------------------------------------------------------
if "startup_intro_complete" not in st.session_state:
    st.session_state.startup_intro_complete = False

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "active_page" not in st.session_state:
    st.session_state.active_page = "dashboard"

if "current_user" not in st.session_state:
    st.session_state.current_user = {}

LEGACY_USER_HEADERS = [
    "user_id",
    "full_name",
    "email",
    "username",
    "password_hash",
    "password_salt",
    "created_at",
    "last_login",
]

USER_HEADERS = LEGACY_USER_HEADERS + [
    "user_type",
    "other_user_type",
    "age",
    "gender",
    "date_of_birth",
    "contact_info",
    "cnic_id",
    "profile_photo",
    "address",
    "blood_group",
    "emergency_contact_name",
    "emergency_contact_phone",
    "pmdc_no",
    "clinic_id",
    "specialty",
    "clinic_name",
    "owner_name",
    "clinic_registration_no",
    "clinic_type",
    "clinic_services",
    "clinic_doctors_count",
]

USER_TYPE_OPTIONS = [
    "Patient",
    "Doctor",
    "Smart Clinic",
    "Smart E-Lab",
    "Smart E-Pharmacy",
    "Smart Hospital",
    "Admin",
    "Others",
]

PUBLIC_CLINIC_SIGNUP_ROLE = "Clinic / Smart Clinic"
CLINIC_USER_TYPES = {
    "smart clinic",
    "clinic",
    "clinic / smart clinic",
    "smart e-lab",
    "smart e-pharmacy",
    "smart hospital",
}
CLINIC_TYPE_OPTIONS = [
    "Smart Clinic",
    "Smart E-Lab",
    "Smart E-Pharmacy",
    "Smart Hospital",
    "Kiosk Clinic",
    "Clinic-in-Box",
    "In-person clinic (own doctors, linked with IHS AI-Cloud)",
    "Other Clinic",
]

# ---------------------------------------------------------
# Signed clinics registry. These three clinics are verified IHS partners
# and are visible in both the patient portal and the doctors portal.
# ---------------------------------------------------------
DEFAULT_CLINIC_ID = "ihs"

CLINICS = [
    {
        "id": "ihs",
        "name": "IHS Smart Clinic",
        "short_name": "IHS",
        "signed": True,
        "services": "General OPD, AI diagnostics, tele-consultation",
        "description": "Flagship IHS clinic; in-clinic and online consultations.",
    },
    {
        "id": "smile",
        "name": "Smile Clinic",
        "short_name": "Smile",
        "signed": True,
        "services": "In-Patient, Home Care, Clinical Drives in Organizations",
        "description": "In-patient beds, home care nursing and corporate health camps.",
    },
    {
        "id": "phc",
        "name": "PHC Clinic",
        "short_name": "PHC",
        "signed": True,
        "services": "In-Patient",
        "description": "Primary Health Centre with in-patient admission facilities.",
    },
]


def get_clinic(clinic_id: str) -> dict[str, object] | None:
    normalized = clean_text(clinic_id).casefold()
    for clinic in CLINICS:
        if str(clinic["id"]).casefold() == normalized:
            return clinic
    return None


def clinic_name(clinic_id: str) -> str:
    clinic = get_clinic(clinic_id)
    return str(clinic["name"]) if clinic else clean_text(clinic_id)


def clinic_choice_labels() -> list[str]:
    return [str(clinic["name"]) for clinic in CLINICS if clinic.get("signed")]


def clinic_id_from_label(label: str) -> str:
    normalized = clean_text(label).casefold()
    for clinic in CLINICS:
        if str(clinic["name"]).casefold() == normalized:
            return str(clinic["id"])
    return ""


def clinic_choice_index(user: dict[str, str]) -> int:
    """Default the check-in clinic to IHS Smart Clinic."""
    for index, label in enumerate(clinic_choice_labels()):
        if clinic_id_from_label(label).casefold() == DEFAULT_CLINIC_ID.casefold():
            return index
    return 0


def signed_clinics() -> list[dict[str, object]]:
    return [clinic for clinic in CLINICS if clinic.get("signed")]

PATIENT_HEADERS = [
    "user_id",
    "full_name",
    "age",
    "gender",
    "symptoms",
    "disease",
    "notes",
    "updated_at",
]

PATIENT_ID_PATTERN = re.compile(r"^P-(\d+)$", re.IGNORECASE)
DOCTOR_ID_PATTERN = re.compile(r"^D-(\d+)$", re.IGNORECASE)
CLINIC_ID_PATTERN = re.compile(r"^C-(\d+)$", re.IGNORECASE)
USER_ID_START = 1001
USER_ID_LOCK = threading.Lock()


def is_clinic_user_type(value: object) -> bool:
    """Return True for any clinic-style account, including partner clinics."""
    return clean_text(value).casefold() in CLINIC_USER_TYPES


def generate_unique_user_id(users: list[dict[str, str]], user_type: str = "Patient") -> str:
    """Return the next readable ID: P-####, D-#### or C-#### for clinics."""
    normalized_type = clean_text(user_type).casefold()
    is_doctor = normalized_type == "doctor"
    is_clinic = is_clinic_user_type(user_type)
    if is_clinic:
        prefix = "C"
        pattern = CLINIC_ID_PATTERN
    elif is_doctor:
        prefix = "D"
        pattern = DOCTOR_ID_PATTERN
    else:
        prefix = "P"
        pattern = PATIENT_ID_PATTERN
    used_numbers = set()
    for user in users:
        match = pattern.fullmatch(clean_text(user.get("user_id")))
        if match:
            used_numbers.add(int(match.group(1)))

    next_number = max(used_numbers, default=USER_ID_START - 1) + 1
    while next_number in used_numbers:
        next_number += 1
    return f"{prefix}-{next_number}"




def clean_text(value: object) -> str:
    """Convert a spreadsheet value to clean text."""
    return str(value or "").strip()


def normalize_username(username: str) -> str:
    """Usernames are stored in lowercase for reliable login checks."""
    return username.strip().lower()


def normalize_email(email: str) -> str:
    return email.strip().lower()


def valid_email(email: str) -> bool:
    return re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email.strip()) is not None


def hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    """Hash a password using PBKDF2. The real password is never saved."""
    salt = bytes.fromhex(salt_hex) if salt_hex else os.urandom(16)
    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        200_000,
    ).hex()
    return password_hash, salt.hex()


def password_matches(password: str, saved_hash: str, saved_salt: str) -> bool:
    try:
        calculated_hash, _ = hash_password(password, saved_salt)
        return hmac.compare_digest(calculated_hash, saved_hash)
    except (TypeError, ValueError):
        return False


def read_google_sheet_settings() -> tuple[str, str]:
    """Read Google Sheet settings from the local google_config.json file."""
    if not GOOGLE_CONFIG_FILE.exists():
        raise FileNotFoundError(
            "google_config.json was not found.\n"
            f"Expected location: {GOOGLE_CONFIG_FILE}\n"
            f"App location: {Path(__file__).resolve()}"
        )

    try:
        config = json.loads(
            GOOGLE_CONFIG_FILE.read_text(encoding="utf-8-sig")
        )
    except json.JSONDecodeError as error:
        raise ValueError(
            f"google_config.json is not valid JSON: {error}"
        ) from error

    sheet_config = config.get("google_sheet", config)
    spreadsheet_id = clean_text(sheet_config.get("spreadsheet_id"))
    worksheet_name = clean_text(
        sheet_config.get("worksheet_name")
    ) or "Users"

    if (
        not spreadsheet_id
        or spreadsheet_id == "PASTE_YOUR_SPREADSHEET_ID_HERE"
    ):
        raise ValueError(
            "Add your real Google spreadsheet ID to google_config.json."
        )

    return spreadsheet_id, worksheet_name


@st.cache_resource(show_spinner=False)
def get_users_worksheet():
    """Connect to the Google Sheet used as the user database."""
    import gspread
    from google.oauth2.service_account import Credentials

    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]

    # Hosted build: the read-only folder cannot hold the credential file, so
    # build the credentials straight from the secret dict when available.
    # The desktop build prefers the JSON file beside app.py; the dict and the
    # file paths are equivalent, so preferring the file keeps every desktop
    # behaviour identical.
    credentials = None
    service_account_info = _cloud_service_account_info()
    if not service_account_info and SERVICE_ACCOUNT_FILE.exists():
        file_error = None
        try:
            credentials = Credentials.from_service_account_file(
                str(SERVICE_ACCOUNT_FILE),
                scopes=scopes,
            )
        except Exception as error:
            file_error = error
            # Some deployments keep a broken/malformed key file but provide a
            # valid service account in secrets. Try the secret-backed info next.
            try:
                with open(SERVICE_ACCOUNT_FILE, "r", encoding="utf-8") as fh:
                    import json as _json
                    file_info = _json.load(fh)
                if isinstance(file_info, dict) and file_info.get("client_email") and file_info.get("private_key"):
                    service_account_info = _normalize_service_account_info(file_info)
            except Exception:
                pass
            if not service_account_info:
                raise ValueError(
                    "The service-account file was found, but Google could not "
                    "read it.\n"
                    f"File being used: {SERVICE_ACCOUNT_FILE}\n"
                    f"Original error: {file_error}"
                ) from file_error
    if credentials is None:
        if service_account_info:
            credentials = Credentials.from_service_account_info(
                service_account_info,
                scopes=scopes,
            )
        else:
            files_in_app_folder = ", ".join(
                sorted(path.name for path in BASE_DIR.iterdir())
            )
            secret_names: list[str] = []
            try:
                items = list(getattr(st.secrets, "items", lambda: [])())
                secret_names = sorted(str(key) for key, _ in items)
            except Exception:
                secret_names = []
            env_flags = {
                key: bool(os.environ.get(key))
                for key in (
                    "CLOUD_DEPLOY",
                    "GOOGLE_SERVICE_ACCOUNT_FILE",
                    "GOOGLE_SERVICE_ACCOUNT_JSON",
                    "GOOGLE_CONFIG_JSON",
                )
            }
            raise FileNotFoundError(
                "No Google service-account key could be found.\n"
                f"Checked: {BASE_DIR / 'service_account.json'}\n"
                f"Also checked: {BASE_DIR / 'clinical_chatbot' / 'service_account.json'}\n"
                "You may also set GOOGLE_SERVICE_ACCOUNT_FILE to the key path.\n"
                f"App being executed: {Path(__file__).resolve()}\n"
                f"Files found in that folder: {files_in_app_folder}\n"
                "Streamlit secrets keys present: "
                + (", ".join(secret_names) if secret_names else "(none detected)")
                + "\n"
                "Env presence: "
                + ", ".join(f"{key}={flag}" for key, flag in env_flags.items())
            )

    client = gspread.authorize(credentials)
    spreadsheet_id, worksheet_name = read_google_sheet_settings()

    try:
        spreadsheet = _call_with_retry(lambda: client.open_by_key(spreadsheet_id), attempts=5, base_delay=0.6, label="open spreadsheet")
    except gspread.exceptions.SpreadsheetNotFound as error:
        raise ValueError(
            "The spreadsheet could not be opened. Check that the "
            "spreadsheet ID is correct and that the Google Sheet is "
            "shared with the client_email from service_account.json "
            "with Editor access."
        ) from error
    except (gspread.exceptions.APIError, PermissionError) as error:
        # Provide a clearer message when Google returns a 403 / permission error
        client_email = None
        try:
            sa_info = _cloud_service_account_info()
            if not sa_info and SERVICE_ACCOUNT_FILE.exists():
                sa_info = json.loads(
                    SERVICE_ACCOUNT_FILE.read_text(encoding="utf-8")
                )
            if sa_info:
                client_email = sa_info.get("client_email")
        except Exception:
            client_email = None

        email_msg = (
            f" Share the sheet with {client_email} (client_email in service_account.json) with Editor access."
            if client_email
            else " Ensure the service account has access to the sheet with Editor rights."
        )

        raise ValueError(
            "The Google API returned a permission error when opening the spreadsheet." + email_msg
        ) from error

    try:
        worksheet = spreadsheet.worksheet(worksheet_name)
    except gspread.WorksheetNotFound:
        worksheet = spreadsheet.add_worksheet(
            title=worksheet_name,
            rows=1000,
            cols=len(USER_HEADERS),
        )
    # First-read can also fail transiently; retry the row read.
    try:
        first_row = _call_with_retry(lambda: [clean_text(v) for v in worksheet.row_values(1)], attempts=3, base_delay=0.4, label="read Users header")
    except Exception:
        first_row = []

    if not first_row:
        worksheet.append_row(USER_HEADERS, value_input_option="RAW")
    elif first_row != USER_HEADERS:
        # Upgrade every previous SMART CDSS user-sheet version by appending
        # only the missing columns. Existing accounts and values are preserved.
        if first_row == USER_HEADERS[:len(first_row)]:
            worksheet.resize(cols=len(USER_HEADERS))
            for column_number, header in enumerate(
                USER_HEADERS[len(first_row):],
                start=len(first_row) + 1,
            ):
                worksheet.update_cell(1, column_number, header)
        else:
            raise ValueError(
                f'The first row of the "{worksheet_name}" worksheet must begin with: '
                + ", ".join(LEGACY_USER_HEADERS)
            )

    return worksheet


@st.cache_resource(show_spinner=False)
def get_patients_worksheet():
    """Connect to the Patients worksheet in the configured Google spreadsheet."""
    import gspread
    from google.oauth2.service_account import Credentials

    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    service_account_info = _cloud_service_account_info()
    credentials = None
    if service_account_info:
        credentials = Credentials.from_service_account_info(service_account_info, scopes=scopes)
    elif SERVICE_ACCOUNT_FILE.exists():
        try:
            credentials = Credentials.from_service_account_file(str(SERVICE_ACCOUNT_FILE), scopes=scopes)
        except Exception:
            try:
                import json as _json
                with open(SERVICE_ACCOUNT_FILE, "r", encoding="utf-8") as fh:
                    file_info = _json.load(fh)
                if isinstance(file_info, dict) and file_info.get("client_email") and file_info.get("private_key"):
                    credentials = Credentials.from_service_account_info(
                        _normalize_service_account_info(file_info), scopes=scopes
                    )
            except Exception:
                credentials = None
    if credentials is None:
        raise FileNotFoundError(
            "No usable Google service-account key was found. Check secrets or the service_account.json file."
        )
    client = gspread.authorize(credentials)

    spreadsheet_id, _ = read_google_sheet_settings()
    config = json.loads(GOOGLE_CONFIG_FILE.read_text(encoding="utf-8-sig"))
    sheet_config = config.get("google_sheet", config)
    patient_worksheet_name = clean_text(
        sheet_config.get("patient_worksheet_name")
    ) or "Patients"

    spreadsheet = _call_with_retry(lambda: client.open_by_key(spreadsheet_id), attempts=5, base_delay=0.6, label="open spreadsheet (patients)")
    try:
        worksheet = spreadsheet.worksheet(patient_worksheet_name)
    except gspread.WorksheetNotFound:
        worksheet = spreadsheet.add_worksheet(
            title=patient_worksheet_name,
            rows=1000,
            cols=len(PATIENT_HEADERS),
        )
        worksheet.append_row(PATIENT_HEADERS, value_input_option="RAW")

    first_row = [clean_text(value) for value in worksheet.row_values(1)]
    if not first_row:
        worksheet.append_row(PATIENT_HEADERS, value_input_option="RAW")
    else:
        # Keep existing patient-sheet data/columns intact and add only any
        # required search columns that are missing.
        missing_headers = [
            header for header in PATIENT_HEADERS
            if header not in first_row
        ]
        if missing_headers:
            required_columns = len(first_row) + len(missing_headers)
            if worksheet.col_count < required_columns:
                worksheet.resize(cols=required_columns)
            for column_number, header in enumerate(
                missing_headers,
                start=len(first_row) + 1,
            ):
                worksheet.update_cell(1, column_number, header)

    return worksheet


# ---------------------------------------------------------
# IHS commission tracking (20% of doctor consultation fees)
# ---------------------------------------------------------
COMMISSION_SHEET_NAME = "Commissions"
COMMISSION_HEADERS = [
    "booking_id",
    "date",
    "patient_id",
    "patient_name",
    "doctor_id",
    "doctor_name",
    "service",
    "fee",
    "commission_20pct",
    "status",
    "created_at",
]


def ensure_commissions_worksheet():
    try:
        client = _authorized_sheets_client()
        if client is None:
            return None
        spreadsheet_id, _ = read_google_sheet_settings()
        spreadsheet = _call_with_retry(lambda: client.open_by_key(spreadsheet_id), attempts=5, base_delay=0.6, label="open spreadsheet (patients)")
        try:
            worksheet = spreadsheet.worksheet(COMMISSION_SHEET_NAME)
        except Exception:
            worksheet = spreadsheet.add_worksheet(title=COMMISSION_SHEET_NAME, rows=1000, cols=len(COMMISSION_HEADERS))
            worksheet.append_row(COMMISSION_HEADERS, value_input_option="RAW")
        first_row = [clean_text(value) for value in worksheet.row_values(1)]
        if not first_row:
            worksheet.append_row(COMMISSION_HEADERS, value_input_option="RAW")
        return worksheet
    except Exception:
        return None


def record_commission(
    booking_id: str,
    patient_id: str,
    patient_name: str,
    doctor_id: str,
    doctor_name: str,
    service: str,
    fee: float,
    status: str = "unpaid",
) -> bool:
    try:
        worksheet = ensure_commissions_worksheet()
        if worksheet is None:
            return False
        from datetime import datetime as _dt
        commission = round(float(fee) * 0.20, 2)
        worksheet.append_row(
            [
                booking_id,
                _dt.now().strftime("%Y-%m-%d"),
                patient_id,
                patient_name,
                doctor_id,
                doctor_name,
                service,
                f"{float(fee):.2f}",
                f"{commission:.2f}",
                status,
                _dt.now().strftime("%Y-%m-%d %H:%M"),
            ],
            value_input_option="RAW",
        )
        _invalidate_sheet_cache(list_commissions)
        return True
    except Exception:
        return False


@st.cache_data(ttl=20, show_spinner=False)
def list_commissions() -> list[dict]:
    try:
        worksheet = ensure_commissions_worksheet()
        if worksheet is None:
            return []
        records = worksheet.get_all_records(value_render_option="FORMATTED_VALUE")
    except Exception:
        return []
    out = []
    for idx, record in enumerate(records, start=2):
        if not str(record.get("booking_id") or "").strip():
            continue
        out.append({
            "row": idx,
            "booking_id": clean_text(record.get("booking_id")),
            "date": clean_text(record.get("date")),
            "patient_id": clean_text(record.get("patient_id")),
            "patient_name": clean_text(record.get("patient_name")),
            "doctor_id": clean_text(record.get("doctor_id")),
            "doctor_name": clean_text(record.get("doctor_name")),
            "service": clean_text(record.get("service")),
            "fee": clean_text(record.get("fee")),
            "commission": clean_text(record.get("commission_20pct")),
            "status": clean_text(record.get("status")).lower(),
            "created_at": clean_text(record.get("created_at")),
        })
    return out


def mark_commission_status(row: int, status: str) -> bool:
    try:
        worksheet = ensure_commissions_worksheet()
        if worksheet is None:
            return False
        headers = [clean_text(h) for h in worksheet.row_values(1)]
        col = headers.index("status") + 1 if "status" in headers else None
        if not col:
            col = 10
        worksheet.update_cell(int(row), int(col), status)
        _invalidate_sheet_cache(list_commissions)
        return True
    except Exception:
        return False


# ---------------------------------------------------------
# Service usage (local testing limits for doctor accounts)
# ---------------------------------------------------------

def _read_service_usage_unlocked() -> dict[str, dict[str, int]]:
    if not SERVICE_USAGE_FILE.is_file():
        return {}
    try:
        data = json.loads(SERVICE_USAGE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_service_usage_count(user_id: str, service_key: str) -> int:
    uid = clean_text(user_id)
    key = clean_text(service_key).casefold()
    if not uid or not key:
        return 0
    with SERVICE_USAGE_LOCK:
        data = _read_service_usage_unlocked()
        user_row = data.get(uid, {})
        if not isinstance(user_row, dict):
            return 0
        try:
            return max(0, int(user_row.get(key, 0) or 0))
        except Exception:
            return 0


def record_service_usage(user_id: str, service_key: str) -> int:
    uid = clean_text(user_id)
    key = clean_text(service_key).casefold()
    if not uid or not key:
        return 0
    with SERVICE_USAGE_LOCK:
        data = _read_service_usage_unlocked()
        user_row = data.get(uid, {})
        if not isinstance(user_row, dict):
            user_row = {}
        try:
            current = max(0, int(user_row.get(key, 0) or 0))
        except Exception:
            current = 0
        current += 1
        user_row[key] = current
        data[uid] = user_row
        tmp = SERVICE_USAGE_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(SERVICE_USAGE_FILE)
        return current


def doctor_service_limit(service_key: str) -> int | None:
    return DOCTOR_FREE_SERVICE_LIMITS.get(clean_text(service_key).casefold())


def doctor_service_status(user_id: str, service_key: str) -> dict[str, object]:
    """Return free-trial usage for a doctor on one service."""
    limit = doctor_service_limit(service_key)
    if limit is None:
        return {"allowed": True, "used": 0, "limit": None, "remaining": None}
    used = get_service_usage_count(user_id, service_key)
    remaining = max(0, limit - used)
    return {"allowed": used < limit, "used": used, "limit": limit, "remaining": remaining}


# ---------------------------------------------------------
# Service subscriptions (payment records live in the shared
# spreadsheet). Admins mark a service Active / Pending / Revoked
# after verifying payment; the app then unlocks or blocks it for
# the patient. A patient keeps working by default until a row
# exists for their account, so no access regressions.
# ---------------------------------------------------------
PAYMENT_SHEET_NAME = "Payments"
PAYMENT_HEADERS = [
    "patient_id",
    "patient_name",
    "service",
    "status",
    "amount",
    "payment_reference",
    "verified_by",
    "updated_at",
    "receipt_file",
]
SERVICE_KEY_TO_LABEL = {
    "registration": "Patient Registration (one-time); Rs. 280",
    "screening": "Screening & Medical Record; Rs. 560",
    "full_diagnostics": "Full Initial Diagnostics; Rs. 840",
    "specialty_diagnostics": "Specialty Diagnostics; Rs. 840",
    "brain_stroke": "Brain Stroke Diagnosis; Rs. 840",
    "heart_disease": "Heart Disease Diagnosis; Rs. 840",
    "breast_cancer": "Breast Cancer Diagnosis; Rs. 840",
    "clinical_chatbot": "Smart Clinic Symptom Checker; Rs. 560",
    "appointment_booking": "Appointment Booking; Rs. 560",
    "doctor_gp": "GP Consultation; Rs. 1,000",
    "doctor_specialist": "Specialist Consultation; Rs. 2,500",
    "clinic_slot_bundle": "100 Registration Slots; Rs. 14,000",
    "clinic_records_bundle": "Screening & Records (100 patients); Rs. 28,000",
    "clinic_diagnostics": "Full Initial Diagnostics (clinic); Rs. 560 / patient",
    "clinic_specialty_diagnostics": "Specialty Diagnostics (clinic); Rs. 560 / patient",
    "clinic_appointment_booking": "Appointment Booking (clinic); Rs. 280 / patient",
    "clinic_doctor_gp": "GP Consultation (clinic); Rs. 1,000 / patient",
    "clinic_doctor_specialist": "Specialist Consultation (clinic); Rs. 2,500 / patient",
    "doctor_ai_diagnostics": "Full AI Diagnostics (doctor); Rs. 560 / patient",
    "doctor_specialty_diagnostics": "Specialty AI Diagnostics (doctor); Rs. 560 / patient",
    "doctor_appointment_booking": "Appointment Booking (doctor); 30% of consult fee",
}


def _call_with_retry(fn, attempts: int = 5, base_delay: float = 0.4, label: str = "operation"):
    """Retry a flaky Google Sheets / Google API call with exponential backoff.

    The local network to Google occasionally drops TLS mid-handshake; a single
    aborted attempt must not permanently lock out sign-in or every dashboard read.
    """
    import time as _time
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as error:
            last_exc = error
            msg = str(error).lower()
            rate_limited = any(
                token in msg
                for token in (
                    "429", "quota exceeded", "rate limit", "resource_exhausted",
                    "too many requests",
                )
            )
            transient = (
                "connection aborted", "remotedisconnected", "disconnected",
                "unexpected_eof", "ssl", "timeout", "timed out",
                "connection reset", "connection refused",
            )
            if rate_limited:
                # Google Sheets quotas reset after a minute. Retry briefly in
                # case the window has just rolled over, then let the caller
                # show a clear "wait a moment" message instead of spamming.
                if attempt >= min(attempts, 3):
                    break
                _time.sleep(2.0 * attempt)
                continue
            if not any(token in msg for token in transient):
                raise
            if attempt == attempts:
                break
            _time.sleep(base_delay * (2 ** (attempt - 1)))
    raise last_exc


def _invalidate_sheet_cache(*cache_functions) -> None:
    """Drop cached sheet reads after a write so the next page load is fresh."""
    for cache_function in cache_functions:
        try:
            cache_function.clear()
        except Exception:
            pass


def _is_sheet_quota_error(error: object) -> bool:
    message = str(error).lower()
    return any(
        token in message
        for token in (
            "429", "quota exceeded", "rate limit", "resource_exhausted",
            "too many requests",
        )
    )


def _authorized_sheets_client():
    """Return an authorized gspread client, or None when unavailable."""
    import gspread
    from google.oauth2.service_account import Credentials

    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    service_account_info = _cloud_service_account_info()
    file_info = None
    if SERVICE_ACCOUNT_FILE.exists():
        try:
            with open(SERVICE_ACCOUNT_FILE, "r", encoding="utf-8") as fh:
                import json as _json
                loaded = _json.load(fh)
            if isinstance(loaded, dict) and loaded.get("client_email") and loaded.get("private_key"):
                file_info = _normalize_service_account_info(loaded)
        except Exception:
            file_info = None
    chosen = service_account_info or file_info
    if chosen:
        try:
            credentials = Credentials.from_service_account_info(chosen, scopes=scopes)
            return gspread.authorize(credentials)
        except Exception:
            pass
    if not service_account_info and SERVICE_ACCOUNT_FILE.exists():
        try:
            credentials = Credentials.from_service_account_file(
                str(SERVICE_ACCOUNT_FILE), scopes=scopes
            )
            return gspread.authorize(credentials)
        except Exception:
            return None
    return None


@st.cache_resource(show_spinner=False)
def get_payments_worksheet():
    """Connect to (and create if needed) the Payments worksheet."""
    import gspread

    client = _authorized_sheets_client()
    if client is None:
        raise ValueError(
            "Service records unavailable: no Google service-account credentials found."
        )
    spreadsheet_id, _ = read_google_sheet_settings()
    spreadsheet = _call_with_retry(lambda: client.open_by_key(spreadsheet_id), attempts=5, base_delay=0.6, label="open spreadsheet (patients)")
    try:
        worksheet = spreadsheet.worksheet(PAYMENT_SHEET_NAME)
    except gspread.WorksheetNotFound:
        worksheet = spreadsheet.add_worksheet(
            title=PAYMENT_SHEET_NAME, rows=1000, cols=len(PAYMENT_HEADERS)
        )
    first_row = [clean_text(value) for value in worksheet.row_values(1)]
    if not first_row:
        worksheet.append_row(PAYMENT_HEADERS, value_input_option="RAW")
    elif first_row != PAYMENT_HEADERS:
        if first_row == PAYMENT_HEADERS[: len(first_row)]:
            worksheet.resize(cols=len(PAYMENT_HEADERS))
            for column_number, header in enumerate(
                PAYMENT_HEADERS[len(first_row):],
                start=len(first_row) + 1,
            ):
                worksheet.update_cell(1, column_number, header)
        else:
            raise ValueError(
                f'The first row of the "{PAYMENT_SHEET_NAME}" worksheet must be: '
                + ", ".join(PAYMENT_HEADERS)
            )
    return worksheet


@st.cache_data(ttl=20, show_spinner=False)
def list_service_subscriptions() -> list[dict[str, object]]:
    """All service-subscription rows (data rows only). Never raises."""
    rows: list[dict[str, object]] = []
    try:
        worksheet = get_payments_worksheet()
        records = worksheet.get_all_records(value_render_option="FORMATTED_VALUE")
    except Exception:
        return rows
    for index, record in enumerate(records, start=2):
        patient_id = clean_text(record.get("patient_id"))
        if not patient_id:
            continue
        rows.append(
            {
                "row": index,
                "patient_id": patient_id,
                "patient_name": clean_text(record.get("patient_name")),
                "service": clean_text(record.get("service")),
                "status": clean_text(record.get("status")).lower(),
                "amount": clean_text(record.get("amount")),
                "payment_reference": clean_text(record.get("payment_reference")),
                "verified_by": clean_text(record.get("verified_by")),
                "updated_at": clean_text(record.get("updated_at")),
                "receipt_file": clean_text(record.get("receipt_file")),
            }
        )
    return rows


def get_service_subscription(patient_id: str, service: str) -> dict[str, object] | None:
    """Latest subscription row for a patient+service, or None."""
    patient_id = clean_text(patient_id)
    service = clean_text(service).lower()
    if not patient_id or not service:
        return None
    latest = None
    for row in list_service_subscriptions():
        if row["patient_id"] == patient_id and row["service"].lower() == service:
            latest = row
    return latest


def upsert_service_subscription(
    patient_id: str,
    patient_name: str,
    service: str,
    status: str,
    amount: str = "",
    payment_reference: str = "",
    verified_by: str = "admin",
    receipt_file: str = "",
) -> bool:
    """Update an existing patient+service row, or append a new one."""
    patient_id = clean_text(patient_id)
    service_key = clean_text(service).lower() or "other"
    status = clean_text(status).lower()
    if not patient_id:
        return False
    try:
        worksheet = get_payments_worksheet()
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        current = get_service_subscription(patient_id, service_key)
        # Never wipe a previously uploaded receipt when another field changes.
        if not clean_text(receipt_file) and current:
            receipt_file = clean_text(current.get("receipt_file"))
        values = [
            patient_id,
            clean_text(patient_name) or patient_id,
            service_key,
            status,
            clean_text(amount),
            clean_text(payment_reference),
            clean_text(verified_by) or "admin",
            now,
            clean_text(receipt_file),
        ]
        if current and current.get("row"):
            row_number = int(current["row"])
            worksheet.update(
                [[value for value in values]],
                f"A{row_number}:I{row_number}",
                value_input_option="RAW",
            )
        else:
            worksheet.append_row(values, value_input_option="RAW")
        _invalidate_sheet_cache(list_service_subscriptions)
        return True
    except Exception:
        return False


# ---------------------------------------------------------
# Registration requests; patients submit details + receipt; the admin
# creates the login account only after verifying the payment. This is the
# clinic's real process, so no patient account exists before approval.
# ---------------------------------------------------------
REGISTRATION_REQUESTS_SHEET = "RegistrationRequests"
REGISTRATION_REQUEST_HEADERS = [
    "request_id",
    "full_name",
    "cnic",
    "phone",
    "email",
    "date_of_birth",
    "age",
    "gender",
    "address",
    "blood_group",
    "emergency_contact_name",
    "emergency_contact_phone",
    "preferred_username",
    "amount",
    "status",
    "receipt_file",
    "patient_id",
    "created_at",
    "notes",
    # Filled in by the admin approval step. Kept on the request so the clinic
    # can re-send the login details later instead of losing them after the
    # one-time success message.
    "username",
    "temp_password",
    # A request can be for a patient, doctor or clinic. Doctors sign up free
    # and are identified by their PMDC No.; clinics are verified by owner and
    # registration details.
    "user_type",
    "pmdc_no",
    "specialty",
    "clinic_name",
    "owner_name",
    "clinic_registration_no",
    "clinic_type",
    "clinic_services",
    "clinic_doctors_count",
]


@st.cache_resource(show_spinner=False)
def get_registration_requests_worksheet():
    """Connect to (and create if needed) the RegistrationRequests worksheet."""
    import gspread

    client = _authorized_sheets_client()
    if client is None:
        raise ValueError("Registration requests are unavailable: no Google credentials found.")
    spreadsheet_id, _ = read_google_sheet_settings()
    spreadsheet = _call_with_retry(
        lambda: client.open_by_key(spreadsheet_id),
        attempts=5,
        base_delay=0.6,
        label="open spreadsheet (registration requests)",
    )
    try:
        worksheet = spreadsheet.worksheet(REGISTRATION_REQUESTS_SHEET)
    except gspread.WorksheetNotFound:
        worksheet = spreadsheet.add_worksheet(
            title=REGISTRATION_REQUESTS_SHEET,
            rows=1000,
            cols=len(REGISTRATION_REQUEST_HEADERS),
        )
    first_row = [clean_text(value) for value in worksheet.row_values(1)]
    if not first_row:
        worksheet.append_row(REGISTRATION_REQUEST_HEADERS, value_input_option="RAW")
    elif first_row != REGISTRATION_REQUEST_HEADERS:
        # Older sheets were created before the username/temp_password columns
        # existed. Treat blank trailing header cells as missing so the sheet is
        # upgraded in place instead of raising on every admin page load.
        existing_headers = list(first_row)
        while existing_headers and not existing_headers[-1]:
            existing_headers.pop()
        if existing_headers == REGISTRATION_REQUEST_HEADERS[: len(existing_headers)]:
            worksheet.resize(cols=len(REGISTRATION_REQUEST_HEADERS))
            for column_number, header in enumerate(
                REGISTRATION_REQUEST_HEADERS[len(existing_headers) :],
                start=len(existing_headers) + 1,
            ):
                worksheet.update_cell(1, column_number, header)
        else:
            raise ValueError(
                'The first row of the "'
                + REGISTRATION_REQUESTS_SHEET
                + '" worksheet must be: '
                + ", ".join(REGISTRATION_REQUEST_HEADERS)
            )
    return worksheet


@st.cache_data(ttl=15, show_spinner=False)
def list_registration_requests() -> list[dict[str, object]]:
    """All registration requests (never raises)."""
    rows: list[dict[str, object]] = []
    try:
        worksheet = get_registration_requests_worksheet()
        records = worksheet.get_all_records(value_render_option="FORMATTED_VALUE")
    except Exception:
        return rows
    for index, record in enumerate(records, start=2):
        request_id = clean_text(record.get("request_id"))
        if not request_id:
            continue
        row = {"row": index}
        for header in REGISTRATION_REQUEST_HEADERS:
            row[header] = clean_text(record.get(header))
        rows.append(row)
    return rows


def create_registration_request(details: dict[str, str]) -> str:
    """Store a new patient, doctor or clinic request and return its reference."""
    import time

    worksheet = get_registration_requests_worksheet()
    request_id = f"REG-{int(time.time() * 1000) % 1000000000:09d}"
    user_type = clean_text(details.get("user_type")) or "Patient"
    signup_type = user_type.casefold()
    no_fee = signup_type == "doctor" or is_clinic_user_type(user_type)
    values = [
        request_id,
        clean_text(details.get("full_name")),
        clean_text(details.get("cnic")),
        clean_text(details.get("phone")),
        clean_text(details.get("email")),
        clean_text(details.get("date_of_birth")),
        clean_text(details.get("age")),
        clean_text(details.get("gender")),
        clean_text(details.get("address")),
        clean_text(details.get("blood_group")),
        clean_text(details.get("emergency_contact_name")),
        clean_text(details.get("emergency_contact_phone")),
        clean_text(details.get("preferred_username")),
        "0" if no_fee else "280",
        "pending",
        clean_text(details.get("receipt_file")),
        "",
        datetime.now().strftime("%Y-%m-%d %H:%M"),
        "",
        "",  # username (assigned on approval)
        "",  # temp_password (assigned on approval)
        user_type,
        clean_text(details.get("pmdc_no")),
        clean_text(details.get("specialty")),
        clean_text(details.get("clinic_name")),
        clean_text(details.get("owner_name")),
        clean_text(details.get("clinic_registration_no")),
        clean_text(details.get("clinic_type")),
        clean_text(details.get("clinic_services")),
        clean_text(details.get("clinic_doctors_count")),
    ]
    worksheet.append_row(values, value_input_option="RAW")
    _invalidate_sheet_cache(list_registration_requests)
    return request_id


def update_registration_request(
    request_id: str, row_number: int | None = None, **fields
) -> bool:
    """Update selected fields of one registration request.

    ``row_number`` pins the write to the exact sheet row the admin clicked.
    When it is provided only the changed cells are written, so approval does
    not need to re-read the whole registration sheet (which was exhausting the
    Google Sheets read quota).
    """
    try:
        import gspread

        worksheet = get_registration_requests_worksheet()
        if row_number is not None:
            updates = [
                gspread.Cell(
                    int(row_number),
                    REGISTRATION_REQUEST_HEADERS.index(name) + 1,
                    clean_text(value),
                )
                for name, value in fields.items()
                if name in REGISTRATION_REQUEST_HEADERS
            ]
            if updates:
                _call_with_retry(
                    lambda: worksheet.update_cells(updates),
                    attempts=3,
                    base_delay=1.0,
                    label="update registration request",
                )
            _invalidate_sheet_cache(list_registration_requests)
            return True

        target = None
        for row in list_registration_requests():
            if clean_text(row["request_id"]).casefold() == clean_text(request_id).casefold():
                target = row
                break
        if target is None:
            return False
        values = [
            clean_text(target.get(header)) for header in REGISTRATION_REQUEST_HEADERS
        ]
        for name, value in fields.items():
            if name in REGISTRATION_REQUEST_HEADERS:
                values[REGISTRATION_REQUEST_HEADERS.index(name)] = clean_text(value)
        resolved_row = int(target["row"])
        worksheet.update(
            [values],
            f"A{resolved_row}:{chr(ord('A') + len(REGISTRATION_REQUEST_HEADERS) - 1)}{resolved_row}",
            value_input_option="RAW",
        )
        _invalidate_sheet_cache(list_registration_requests)
        return True
    except Exception:
        return False


def delete_registration_request(
    request_id: str, row_number: int | None = None
) -> bool:
    """Permanently remove one registration request row.

    The row number captured from the clicked card is preferred so a duplicate
    request id cannot delete the wrong row. Deleting a request never deletes
    the patient login that was already created from it.
    """
    try:
        worksheet = get_registration_requests_worksheet()
        target = None
        if row_number is not None:
            for row in list_registration_requests():
                if (
                    int(row["row"]) == int(row_number)
                    and clean_text(row["request_id"]).casefold()
                    == clean_text(request_id).casefold()
                ):
                    target = row
                    break
        if target is None:
            for row in list_registration_requests():
                if clean_text(row["request_id"]).casefold() == clean_text(
                    request_id
                ).casefold():
                    target = row
                    break
        if target is None:
            return False
        worksheet.delete_rows(int(target["row"]))
        _invalidate_sheet_cache(list_registration_requests)
        return True
    except Exception:
        return False


# ---------------------------------------------------------
# Clinic affiliations + patient check-ins. Stored in their own worksheets
# so the existing Users / RegistrationRequests contracts stay unchanged.
# ---------------------------------------------------------
DOCTOR_CLINIC_REQUESTS_SHEET = "DoctorClinicRequests"
DOCTOR_CLINIC_REQUEST_HEADERS = [
    "request_id",
    "doctor_id",
    "doctor_name",
    "pmdc_no",
    "clinic_id",
    "clinic_name",
    "status",
    "created_at",
    "notes",
]

CLINIC_CHECKINS_SHEET = "ClinicCheckIns"
CLINIC_CHECKIN_HEADERS = [
    "checkin_id",
    "patient_id",
    "patient_name",
    "clinic_id",
    "clinic_name",
    "visit_type",
    "contact_phone",
    "checked_in_at",
    "notes",
]


def _column_letter(column_number: int) -> str:
    letters = ""
    while column_number:
        column_number, remainder = divmod(column_number - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


@st.cache_resource(show_spinner=False)
def get_clinic_worksheet(sheet_name: str, headers: list[str]):
    """Open (and create/upgrade if needed) a clinic-related worksheet."""
    import gspread

    client = _authorized_sheets_client()
    if client is None:
        raise ValueError(f"{sheet_name} unavailable: no Google credentials found.")
    spreadsheet_id, _ = read_google_sheet_settings()
    spreadsheet = _call_with_retry(
        lambda: client.open_by_key(spreadsheet_id),
        attempts=5,
        base_delay=0.6,
        label=f"open spreadsheet ({sheet_name})",
    )
    try:
        worksheet = spreadsheet.worksheet(sheet_name)
    except gspread.WorksheetNotFound:
        worksheet = spreadsheet.add_worksheet(
            title=sheet_name,
            rows=1000,
            cols=len(headers),
        )
    first_row = [clean_text(value) for value in worksheet.row_values(1)]
    if not first_row:
        worksheet.append_row(headers, value_input_option="RAW")
    elif first_row != headers:
        if first_row == headers[: len(first_row)]:
            worksheet.resize(cols=len(headers))
            for column_number, header in enumerate(
                headers[len(first_row):], start=len(first_row) + 1
            ):
                worksheet.update_cell(1, column_number, header)
        else:
            raise ValueError(
                f'The first row of "{sheet_name}" must begin with: '
                + ", ".join(headers[: len(first_row)])
            )
    return worksheet


def _read_clinic_rows(sheet_name: str, headers: list[str]) -> list[dict[str, str]]:
    try:
        worksheet = get_clinic_worksheet(sheet_name, headers)
        records = worksheet.get_all_records(value_render_option="FORMATTED_VALUE")
    except Exception:
        return []
    rows: list[dict[str, str]] = []
    for index, record in enumerate(records, start=2):
        row = {"row": str(index)}
        for header in headers:
            row[header] = clean_text(record.get(header))
        if any(row[header] for header in headers[:3]):
            rows.append(row)
    return rows


@st.cache_data(ttl=20, show_spinner=False)
def list_doctor_clinic_requests() -> list[dict[str, str]]:
    return _read_clinic_rows(
        DOCTOR_CLINIC_REQUESTS_SHEET, DOCTOR_CLINIC_REQUEST_HEADERS
    )


def create_doctor_clinic_request(
    doctor_id: str,
    doctor_name: str,
    pmdc_no: str,
    clinic_id: str,
    notes: str = "",
) -> str:
    worksheet = get_clinic_worksheet(
        DOCTOR_CLINIC_REQUESTS_SHEET, DOCTOR_CLINIC_REQUEST_HEADERS
    )
    import time as _time

    request_id = f"DCR-{int(_time.time() * 1000) % 1000000000:09d}"
    worksheet.append_row(
        [
            request_id,
            clean_text(doctor_id),
            clean_text(doctor_name),
            clean_text(pmdc_no),
            clean_text(clinic_id),
            clinic_name(clinic_id),
            "pending",
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            clean_text(notes),
        ],
        value_input_option="RAW",
    )
    _invalidate_sheet_cache(list_doctor_clinic_requests)
    return request_id


def update_doctor_clinic_request(
    request_id: str, row_number: int | None = None, **fields
) -> bool:
    """Update one doctor clinic request, pinned to the clicked sheet row."""
    try:
        worksheet = get_clinic_worksheet(
            DOCTOR_CLINIC_REQUESTS_SHEET, DOCTOR_CLINIC_REQUEST_HEADERS
        )
        target = None
        if row_number is not None:
            for row in list_doctor_clinic_requests():
                if int(row["row"]) == int(row_number):
                    target = row
                    break
        if target is None:
            for row in list_doctor_clinic_requests():
                if clean_text(row["request_id"]).casefold() == clean_text(request_id).casefold():
                    target = row
                    break
        if target is None:
            return False
        values = [
            clean_text(target.get(header))
            for header in DOCTOR_CLINIC_REQUEST_HEADERS
        ]
        for key, value in fields.items():
            if key in DOCTOR_CLINIC_REQUEST_HEADERS:
                values[DOCTOR_CLINIC_REQUEST_HEADERS.index(key)] = clean_text(value)
        target_row = int(target["row"])
        last_column = _column_letter(len(DOCTOR_CLINIC_REQUEST_HEADERS))
        worksheet.update(
            [values],
            f"A{target_row}:{last_column}{target_row}",
            value_input_option="RAW",
        )
        _invalidate_sheet_cache(list_doctor_clinic_requests)
        return True
    except Exception:
        return False


PATIENT_CLINIC_REQUESTS_SHEET = "PatientClinicRequests"
PATIENT_CLINIC_REQUEST_HEADERS = [
    "request_id",
    "patient_id",
    "patient_name",
    "clinic_id",
    "clinic_name",
    "status",
    "created_at",
    "notes",
]


@st.cache_data(ttl=20, show_spinner=False)
def list_patient_clinic_requests() -> list[dict[str, str]]:
    return _read_clinic_rows(
        PATIENT_CLINIC_REQUESTS_SHEET, PATIENT_CLINIC_REQUEST_HEADERS
    )


def create_patient_clinic_request(
    patient_id: str,
    patient_name: str,
    clinic_id: str,
    notes: str = "",
) -> str:
    worksheet = get_clinic_worksheet(
        PATIENT_CLINIC_REQUESTS_SHEET, PATIENT_CLINIC_REQUEST_HEADERS
    )
    import time as _time

    request_id = f"PCR-{int(_time.time() * 1000) % 1000000000:09d}"
    worksheet.append_row(
        [
            request_id,
            clean_text(patient_id),
            clean_text(patient_name),
            clean_text(clinic_id),
            clinic_name(clinic_id),
            "pending",
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            clean_text(notes),
        ],
        value_input_option="RAW",
    )
    _invalidate_sheet_cache(list_patient_clinic_requests)
    return request_id


def update_patient_clinic_request(
    request_id: str, row_number: int | None = None, **fields
) -> bool:
    """Update one patient clinic request, pinned to the clicked sheet row."""
    try:
        worksheet = get_clinic_worksheet(
            PATIENT_CLINIC_REQUESTS_SHEET, PATIENT_CLINIC_REQUEST_HEADERS
        )
        target = None
        if row_number is not None:
            for row in list_patient_clinic_requests():
                if int(row["row"]) == int(row_number):
                    target = row
                    break
        if target is None:
            for row in list_patient_clinic_requests():
                if clean_text(row["request_id"]).casefold() == clean_text(request_id).casefold():
                    target = row
                    break
        if target is None:
            return False
        values = [
            clean_text(target.get(header))
            for header in PATIENT_CLINIC_REQUEST_HEADERS
        ]
        for key, value in fields.items():
            if key in PATIENT_CLINIC_REQUEST_HEADERS:
                values[PATIENT_CLINIC_REQUEST_HEADERS.index(key)] = clean_text(value)
        target_row = int(target["row"])
        last_column = _column_letter(len(PATIENT_CLINIC_REQUEST_HEADERS))
        worksheet.update(
            [values],
            f"A{target_row}:{last_column}{target_row}",
            value_input_option="RAW",
        )
        _invalidate_sheet_cache(list_patient_clinic_requests)
        return True
    except Exception:
        return False


def link_clinic_to_user(user_id: str, clinic_id: str) -> bool:
    """Add one clinic to a user while keeping IHS Smart Clinic as the primary link."""
    user = find_user_by_id(user_id)
    if not user:
        return False
    current = [
        part.strip()
        for part in clean_text(user.get("clinic_id", "")).split(",")
        if part.strip()
    ]
    lower_current = [item.casefold() for item in current]
    if DEFAULT_CLINIC_ID.casefold() not in lower_current:
        current.insert(0, DEFAULT_CLINIC_ID)
        lower_current.insert(0, DEFAULT_CLINIC_ID.casefold())
    if clinic_id and clinic_id.casefold() not in lower_current:
        current.append(clinic_id)
    return update_user_fields(user_id, {"clinic_id": ",".join(current)})


@st.cache_data(ttl=20, show_spinner=False)
def list_patient_checkins(patient_id: str = "") -> list[dict[str, str]]:
    rows = _read_clinic_rows(CLINIC_CHECKINS_SHEET, CLINIC_CHECKIN_HEADERS)
    if patient_id:
        normalized = clean_text(patient_id).casefold()
        rows = [r for r in rows if clean_text(r["patient_id"]).casefold() == normalized]
    return rows


def record_patient_checkin(
    patient_id: str,
    patient_name: str,
    clinic_id: str,
    visit_type: str,
    contact_phone: str,
    notes: str = "",
) -> str:
    worksheet = get_clinic_worksheet(CLINIC_CHECKINS_SHEET, CLINIC_CHECKIN_HEADERS)
    import time as _time

    checkin_id = f"CHK-{int(_time.time() * 1000) % 1000000000:09d}"
    worksheet.append_row(
        [
            checkin_id,
            clean_text(patient_id),
            clean_text(patient_name),
            clean_text(clinic_id),
            clinic_name(clinic_id),
            clean_text(visit_type),
            clean_text(contact_phone),
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            clean_text(notes),
        ],
        value_input_option="RAW",
    )
    _invalidate_sheet_cache(list_patient_checkins)
    return checkin_id


def normalize_pmdc(value: str) -> str:
    """PMDC numbers are compared as digits so 12345 and 012345 match."""
    return re.sub(r"\D", "", clean_text(value))


def render_registration_receipt_uploader(request_id: str, full_name: str) -> None:
    """Attach a receipt to a registration request and keep it visible."""
    state_key = f"registration_receipt_{request_id}"
    saved_path = clean_text(st.session_state.get(state_key))

    if saved_path:
        receipt_file = BASE_DIR / saved_path
        if receipt_file.is_file():
            st.success(
                "✅ Receipt of payment uploaded. The clinic can view it while "
                "approving your request."
            )
            message = _wa_receipt_message(
                "", "Patient Registration", 280, request_id, receipt_file.name
            )
            st.link_button(
                "📲 Send this receipt on WhatsApp",
                _wa_link(message),
                use_container_width=True,
            )
            st.download_button(
                "⬇️ Download receipt",
                data=receipt_file.read_bytes(),
                file_name=receipt_file.name,
                key=f"request_receipt_download_{request_id}",
                use_container_width=True,
            )
        else:
            st.warning("The uploaded receipt file is missing from this machine.")
        if st.button(
            "Upload a different receipt",
            key=f"request_receipt_replace_{request_id}",
            use_container_width=True,
        ):
            st.session_state.pop(state_key, None)
            st.rerun()
        return

    uploaded = st.file_uploader(
        "Upload your Rs. 280 receipt (JPG, PNG, WEBP or PDF, up to 10 MB)",
        type=["jpg", "jpeg", "png", "webp", "pdf"],
        key=f"request_receipt_{request_id}",
    )
    if uploaded is None:
        return
    st.caption(f"Selected: {uploaded.name}")
    if not st.button(
        "Upload receipt",
        key=f"request_receipt_upload_{request_id}",
        use_container_width=True,
        type="primary",
    ):
        return
    try:
        path = save_payment_receipt(
            clean_text(full_name) or "patient",
            "registration_request",
            request_id,
            uploaded,
        )
    except Exception as error:
        st.error(str(error))
        return
    if update_registration_request(request_id, receipt_file=path):
        st.session_state[state_key] = path
        st.rerun()
    else:
        st.error("Receipt saved locally, but the request could not be updated. Try again.")


def service_access_allowed(
    patient_id: str, service: str
) -> tuple[bool, str, dict[str, object]]:
    """Allow by default (no rows yet); block only when an explicit row exists
    and its status is not 'active'. Doctors get limited free test runs, then pay."""
    if current_user_is_admin():
        return True, "", {}
    patient_id = clean_text(patient_id)
    if not patient_id:
        return True, "", {}
    subscription = get_service_subscription(patient_id, service)
    if subscription is not None:
        status = str(subscription.get("status", "active")).lower()
        if status == "active":
            return True, "", subscription
        label = SERVICE_KEY_TO_LABEL.get(str(service).lower(), str(service))
        message = (
            f"The **{label}** service is currently **{status.title()}** for your "
            "account. Contact your clinic or administrator to activate it, or "
            "check your payment status."
        )
        return False, message, subscription

    if current_user_is_doctor():
        limit = doctor_service_limit(service)
        if limit is None:
            return True, "", {}
        usage = doctor_service_status(patient_id, service)
        if usage["allowed"]:
            remaining = usage["remaining"]
            return True, f"Doctor trial: {remaining} free run(s) left out of {limit}.", {"doctor_trial": True, **usage}
        label = SERVICE_KEY_TO_LABEL.get(str(service).lower(), str(service))
        return False, (
            f"Free doctor trial used ({usage['used']}/{limit}). "
            f"Please pay to continue using **{label}**."
        ), {"doctor_trial": True, **usage}

    return True, "", {}


# ---------------------------------------------------------
# Demo (local) payment gateway; LOCAL SIMULATION ONLY.
# No real money moves and nothing leaves this machine; card fields
# are never stored. The real gateway (PayFast / JazzCash) will reuse
# this exact unlock path: create session → user pays → verify →
# upsert_service_subscription(status="active").
# ---------------------------------------------------------
try:
    from payments.catalog import SERVICE_CATALOG  # shared with webhook server
except Exception:
    SERVICE_CATALOG = {
        "full_diagnostics": {"label": "Full Diagnostics", "price": 500},
        "clinical_chatbot": {"label": "Clinical Chatbot", "price": 150},
        "brain_stroke": {"label": "Brain Stroke Diagnosis", "price": 300},
        "heart_disease": {"label": "Heart Disease Diagnosis", "price": 200},
        "breast_cancer": {"label": "Breast Cancer Diagnosis", "price": 250},
    }


def _service_price(service_key: str) -> tuple[str, int]:
    entry = SERVICE_CATALOG.get(clean_text(service_key).lower())
    if entry:
        return entry["label"], entry["price"]
    return str(service_key).replace("_", " ").title(), 0


BANK_DETAILS = {
    "bank": "Askari",
    "account_title": "Smart E-Health (SMC- PVT) LTD",
    "account_number": "07250200024687",
    "iban": "PK65ASCM0007450200024687",
}
WHATSAPP_NUMBER = "923305590011"


def _wa_link(prefilled: str) -> str:
    import urllib.parse
    return f"https://wa.me/{WHATSAPP_NUMBER}?text={urllib.parse.quote(prefilled)}"


def _wa_receipt_message(
    patient_id: str, label: str, amount, reference: str, receipt_name: str = ""
) -> str:
    """Prefilled WhatsApp confirmation that matches the uploaded receipt."""
    text = (
        f"Assalamualaikum, I have paid PKR {amount} for {label}. "
        + (f"Patient ID: {patient_id}. " if patient_id else "")
        + f"Reference: {reference}. "
    )
    if receipt_name:
        text += f"Receipt: {receipt_name} (uploaded in the IHS app, attached here). "
    else:
        text += "Receipt attached. "
    return text + "Please verify and activate my service. JazakAllah."


def _pending_reference(service_key: str) -> str:
    key = f"pay_ref_{service_key}"
    ref = st.session_state.get(key)
    if not ref:
        import time
        ref = f"IHS-{int(time.time() * 1000) % 1000000000:09d}"
        st.session_state[key] = ref
    return ref


def render_payment_gate(service_key: str, identity: dict, subscription: dict | None) -> None:
    """Blocked-service view: service price + manual bank-transfer payment +
    WhatsApp receipt link (client's real process) + demo card checkout."""
    label, price = _service_price(service_key)
    status_value = str((subscription or {}).get("status", "pending")).title()
    ref_on_file = clean_text(str((subscription or {}).get("payment_reference", "") or ""))
    if ref_on_file:
        pending_ref = ref_on_file
    else:
        pending_ref = _pending_reference(service_key)

    st.warning(
        f"**{label}** is currently **{status_value}** for your account. "
        "Pay via bank transfer, then upload the receipt here (or send it on "
        "WhatsApp) for confirmation to activate it."
    )
    st.markdown(
        f"""
        <div style="border:1px solid #e2e8f0; border-radius:16px; padding:18px 20px;
                    background:#ffffff; max-width:520px;
                    box-shadow:0 10px 30px rgba(15,23,42,.08);">
          <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:.08em; color:#64748b;">Service price</div>
          <div style="font-size:1.9rem; font-weight:800; color:#0f172a;">PKR {price}</div>
          <div style="color:#64748b; margin-top:2px;">One-time activation for <b>{label}</b></div>

          <div style="margin-top:12px; font-size:0.75rem; text-transform:uppercase; letter-spacing:.08em; color:#64748b;">Pay to this bank account</div>
          <div style="margin-top:6px; font-size:0.9rem; color:#0f172a; line-height:1.6;">
            Bank: <b>{BANK_DETAILS['bank']}</b><br/>
            A/C Title: <b>{BANK_DETAILS['account_title']}</b><br/>
            A/C No: <b>{BANK_DETAILS['account_number']}</b><br/>
            IBAN: <b>{BANK_DETAILS['iban']}</b>
          </div>

          <div style="margin-top:12px; font-size:0.85rem; color:#0f172a;">
            Your reference: <b>{pending_ref}</b><br/>
            <span style="color:#64748b;">Quote this reference in your transfer and receipt.</span>
          </div>
          {f'<div style="margin-top:8px; font-size:0.8rem; color:#475569;">Payment reference on record: {ref_on_file}</div>' if ref_on_file else ""}
          <div style="margin-top:12px; font-size:0.8rem; color:#1d4ed8; background:#eff6ff;
                      border:1px solid #bfdbfe; border-radius:10px; padding:8px 10px;">
            Payment is <b>manual</b>: transfer the amount, then <b>upload the receipt below for confirmation</b>
            (or send the photo on WhatsApp) with the reference. The clinic verifies and activates your service.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    wa_message = _wa_receipt_message(
        identity.get("user_id", ""), label, price, pending_ref
    )
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button(f"✅  I have paid (PKR {price})",
                     key=f"pay_paid_{service_key}", use_container_width=True, type="primary"):
            ok = upsert_service_subscription(
                patient_id=identity.get("user_id", ""),
                patient_name=identity.get("name", ""),
                service=clean_text(service_key).lower(),
                status="pending",
                amount=str(price),
                payment_reference=pending_ref,
                verified_by="pending (WhatsApp receipt)",
            )
            if ok:
                st.success("Payment noted. Please upload the receipt below (or send it on WhatsApp) for confirmation; the clinic will verify and activate the service.")
                st.rerun()
            else:
                st.error("Could not record the payment (Google Sheets unreachable). Try again.")
    with btn_col2:
        st.link_button("📲  Send receipt on WhatsApp",
                       _wa_link(wa_message),
                       use_container_width=True)

    st.divider()
    st.markdown("##### Or upload your receipt here")
    st.caption("Attach the bank-transfer receipt any time; the clinic verifies it from here.")
    render_receipt_uploader(service_key, label, price, pending_ref)

    form_key = f"demo_pay_open_{service_key}"
    with st.expander("Demo card checkout (testing only)", expanded=False):
        if st.button(f"Pay PKR {price} now (Demo)", key=f"demo_pay_btn_{service_key}",
                     use_container_width=True, type="secondary"):
            st.session_state[form_key] = True

        if st.session_state.get(form_key):
            with st.form(f"demo_checkout_{service_key}", clear_on_submit=False):
                st.markdown("##### Demo checkout")
                holder = st.text_input(
                    "Name on card",
                    value=identity.get("name", ""),
                    key=f"demo_holder_{service_key}",
                )
                number = st.text_input(
                    "Card number (any 12+ digits for demo)",
                    placeholder="4123 4567 8901 2345",
                    max_chars=19,
                    key=f"demo_number_{service_key}",
                )
                row1, row2 = st.columns(2)
                with row1:
                    expiry = st.text_input(
                        "Expiry (MM/YY)", placeholder="09/28", max_chars=5,
                        key=f"demo_expiry_{service_key}",
                    )
                with row2:
                    cvc = st.text_input(
                        "CVC", placeholder="123", max_chars=4, type="password",
                        key=f"demo_cvc_{service_key}",
                    )
                if st.form_submit_button("Complete demo payment",
                                         use_container_width=True, type="primary"):
                    digits = "".join(ch for ch in number if ch.isdigit())
                    if not holder.strip() or len(digits) < 12 or not expiry.strip() or not cvc.strip():
                        st.error("Fill in cardholder name, a card number with at least 12 digits, expiry and CVC.")
                    else:
                        ok = upsert_service_subscription(
                        patient_id=identity.get("user_id", ""),
                        patient_name=identity.get("name", ""),
                        service=clean_text(service_key).lower(),
                        status="active",
                        amount=str(price),
                        payment_reference=f"DEMO-{pending_ref}",
                        verified_by="Demo checkout (testing)",
                    )
                    if ok:
                        st.success(f"Payment received; {label} is now **active** (reference DEMO-{pending_ref}).")
                        st.session_state[form_key] = False
                        st.rerun()
                    else:
                        st.error("Could not record the payment (Google Sheets unreachable). Try again.")

    if st.button("← Back to Dashboard", key=f"demo_pay_back_{service_key}", type="tertiary"):
        st.session_state.active_page = "dashboard"
        st.rerun()


def save_payment_receipt(
    patient_id: str, service_key: str, reference: str, uploaded_file
) -> str:
    """Save an uploaded payment receipt locally; return its relative path."""
    if uploaded_file is None:
        return ""
    allowed_types = {
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
        "application/pdf": ".pdf",
    }
    suffix = allowed_types.get(clean_text(uploaded_file.type).lower())
    if not suffix:
        file_name = clean_text(getattr(uploaded_file, "name", "")).lower()
        suffix = next(
            (ext for ext in (".jpg", ".jpeg", ".png", ".webp", ".pdf")
             if file_name.endswith(ext)),
            "",
        )
        if suffix == ".jpeg":
            suffix = ".jpg"
    if not suffix:
        raise ValueError("Receipt must be a JPG, PNG, WEBP or PDF file.")
    file_bytes = uploaded_file.getvalue()
    if len(file_bytes) > 10 * 1024 * 1024:
        raise ValueError("Receipt must be 10 MB or smaller.")

    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", clean_text(patient_id) or "patient")[:40]
    safe_service = re.sub(r"[^A-Za-z0-9_-]", "_", clean_text(service_key))[:40]
    safe_ref = re.sub(
        r"[^A-Za-z0-9_-]", "_", clean_text(reference) or "receipt"
    )[:40]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = PAYMENT_RECEIPT_DIR / (
        f"{safe_id}_{safe_service}_{safe_ref}_{stamp}{suffix}"
    )
    destination.write_bytes(file_bytes)
    return str(destination.relative_to(BASE_DIR)).replace("\\", "/")


def render_receipt_uploader(
    service_key: str,
    label: str,
    amount: int,
    reference: str,
    known_patient_id: str = "",
) -> None:
    """Attach a payment receipt at any time; popup, gate, or booking flow."""
    clean_reference = clean_text(reference)
    role_label = "Doctor" if current_user_is_doctor() else "Patient"
    user_id = clean_text(known_patient_id) or _current_user_id()
    if not user_id:
        user_id = clean_text(
            st.text_input(
                f"Your {role_label} ID (needed to attach the receipt)",
                key=f"receipt_pid_{service_key}_{clean_reference}",
            )
        )
    uploaded = st.file_uploader(
        "Upload payment receipt (JPG, PNG, WEBP or PDF, up to 10 MB)",
        type=["jpg", "jpeg", "png", "webp", "pdf"],
        key=f"receipt_file_{service_key}_{clean_reference}",
    )
    if uploaded is None:
        return
    st.caption(f"Selected: {uploaded.name}")
    if not st.button(
        "Upload receipt",
        key=f"receipt_upload_{service_key}_{clean_reference}",
        use_container_width=True,
        type="primary",
    ):
        return
    if not user_id:
        st.warning(f"Enter your {role_label} ID above, then press Upload receipt.")
        return
    try:
        path = save_payment_receipt(user_id, service_key, clean_reference, uploaded)
    except Exception as error:
        st.error(str(error))
        return

    existing = get_service_subscription(user_id, service_key)
    status = clean_text(existing.get("status")) if existing else "pending"
    verified_by = (
        clean_text(existing.get("verified_by")) if existing else ""
    ) or "receipt uploaded by patient"
    current_user = st.session_state.get("current_user") or {}
    ok = upsert_service_subscription(
        patient_id=user_id,
        patient_name=clean_text(current_user.get("full_name"))
        or clean_text(current_user.get("name"))
        or user_id,
        service=service_key,
        status=status or "pending",
        amount=str(amount),
        payment_reference=clean_reference,
        verified_by=verified_by,
        receipt_file=path,
    )
    if ok:
        st.success(
            "Receipt uploaded. The clinic can view it now and activate your payment."
        )
        receipt_file = BASE_DIR / path
        wa_receipt_msg = _wa_receipt_message(
            user_id,
            label,
            amount,
            clean_reference,
            receipt_file.name if receipt_file.is_file() else "",
        )
        wa_cols = st.columns([1.6, 1])
        with wa_cols[0]:
            st.link_button(
                "📲 Send receipt on WhatsApp",
                _wa_link(wa_receipt_msg),
                use_container_width=True,
            )
        with wa_cols[1]:
            if receipt_file.is_file():
                st.download_button(
                    "⬇️ Download receipt",
                    data=receipt_file.read_bytes(),
                    file_name=receipt_file.name,
                    key=f"dl_user_receipt_{service_key}_{clean_reference}",
                    use_container_width=True,
                )
        st.caption(
            "WhatsApp cannot auto-attach a file from a link; tap Download, then "
            "attach the image/PDF in the chat that opens. The reference in the "
            "message matches your uploaded receipt."
        )
    else:
        st.error(
            "Receipt saved on this machine, but the payment record could not be "
            "updated (Google Sheets unreachable). Please try again."
        )


@st.cache_data(ttl=20, show_spinner=False)
def get_all_patients() -> list[dict[str, str]]:
    """Return clinical records plus newly registered patient accounts."""
    worksheet = get_patients_worksheet()
    records = worksheet.get_all_records(expected_headers=PATIENT_HEADERS)
    patients = [
        {key: clean_text(value) for key, value in record.items()}
        for record in records
    ]

    # A patient is searchable immediately after sign-up, even before a
    # clinical record has been added to the Patients worksheet.
    existing_ids = {
        clean_text(patient.get("user_id")).casefold()
        for patient in patients
    }
    for user in get_all_users():
        user_id = clean_text(user.get("user_id"))
        if (
            clean_text(user.get("user_type")).casefold() == "patient"
            and user_id
            and user_id.casefold() not in existing_ids
        ):
            patients.append(
                {
                    "user_id": user_id,
                    "full_name": clean_text(user.get("full_name")),
                    "age": clean_text(user.get("age")),
                    "gender": clean_text(user.get("gender")),
                    "symptoms": "",
                    "disease": "",
                    "notes": "",
                    "updated_at": clean_text(user.get("created_at")),
                }
            )

    return patients


def _contains_query(value: object, query: str) -> bool:
    """Case-insensitive substring matching for patient search fields."""
    return query.casefold() in clean_text(value).casefold()


def search_patients(
    user_id: str = "",
    symptoms: str = "",
    disease: str = "",
) -> list[dict[str, str]]:
    """Search patients using any combination of ID, symptoms, and disease."""
    user_id = clean_text(user_id)
    symptoms = clean_text(symptoms)
    disease = clean_text(disease)

    results = []
    for patient in get_all_patients():
        if user_id and clean_text(patient.get("user_id")).casefold() != user_id.casefold():
            continue
        if symptoms and not _contains_query(patient.get("symptoms"), symptoms):
            continue
        if disease and not _contains_query(patient.get("disease"), disease):
            continue
        results.append(patient)

    return results


def google_sheet_ready() -> tuple[bool, str]:
    try:
        get_users_worksheet()
        return True, ""
    except Exception as error:
        return False, str(error)


@st.cache_data(ttl=20, show_spinner=False)
def get_all_users() -> list[dict[str, str]]:
    worksheet = get_users_worksheet()
    records = worksheet.get_all_records(expected_headers=USER_HEADERS)
    return [
        {key: clean_text(value) for key, value in record.items()}
        for record in records
    ]


def _normalized_header(value: object) -> str:
    """Normalize legacy Google Sheet column names."""
    name = clean_text(value).strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    aliases = {
        "name": "full_name",
        "full_name": "full_name",
        "fullname": "full_name",
        "email_address": "email",
        "email": "email",
        "user_name": "username",
        "username": "username",
        "password_hash": "password_hash",
        "passwordhash": "password_hash",
        "password_salt": "password_salt",
        "passwordsalt": "password_salt",
        "created_at": "created_at",
        "last_login": "last_login",
        "user_id": "user_id",
        "userid": "user_id",
        "user_type": "user_type",
        "other_user_type": "other_user_type",
        "gender": "gender",
        "age": "age",
        "date_of_birth": "date_of_birth",
        "contact_info": "contact_info",
        "cnic_id": "cnic_id",
        "profile_photo": "profile_photo",
    }
    return aliases.get(name, name)


def get_legacy_users() -> list[dict[str, str]]:
    """
    Read accounts created by older releases from their previous worksheet.

    Earlier builds used "User Registration Responses".  The current build uses
    the dedicated "Users" worksheet.  This compatibility reader prevents old
    accounts from becoming impossible to log into after the worksheet upgrade.
    """
    import gspread
    from google.oauth2.service_account import Credentials

    spreadsheet_id, current_worksheet_name = read_google_sheet_settings()
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    service_account_info = _cloud_service_account_info()
    credentials = None
    if service_account_info:
        credentials = Credentials.from_service_account_info(service_account_info, scopes=scopes)
    elif SERVICE_ACCOUNT_FILE.exists():
        try:
            credentials = Credentials.from_service_account_file(str(SERVICE_ACCOUNT_FILE), scopes=scopes)
        except Exception:
            try:
                import json as _json
                with open(SERVICE_ACCOUNT_FILE, "r", encoding="utf-8") as fh:
                    file_info = _json.load(fh)
                if isinstance(file_info, dict) and file_info.get("client_email") and file_info.get("private_key"):
                    credentials = Credentials.from_service_account_info(
                        _normalize_service_account_info(file_info), scopes=scopes
                    )
            except Exception:
                credentials = None
    if credentials is None:
        return []
    spreadsheet = _call_with_retry(lambda: gspread.authorize(credentials).open_by_key(spreadsheet_id), attempts=5, base_delay=0.6, label="open spreadsheet (direct auth)")

    legacy_names = [
        "User Registration Responses",
        "Form Responses 1",
        "Form Responses",
    ]

    legacy_users: list[dict[str, str]] = []
    for worksheet_name in legacy_names:
        if worksheet_name == current_worksheet_name:
            continue
        try:
            worksheet = spreadsheet.worksheet(worksheet_name)
        except gspread.WorksheetNotFound:
            continue

        values = worksheet.get_all_values()
        if len(values) < 2:
            continue

        headers = [_normalized_header(value) for value in values[0]]
        # Only treat a sheet as an old account database when it contains the
        # fields needed for secure password verification.
        required = {"email", "username", "password_hash", "password_salt"}
        if not required.issubset(set(headers)):
            continue

        for row_number, values_row in enumerate(values[1:], start=2):
            padded = list(values_row) + [""] * max(0, len(headers) - len(values_row))
            record = {
                header: clean_text(padded[index])
                for index, header in enumerate(headers)
                if header
            }
            if not record.get("username") and not record.get("email"):
                continue
            record["__legacy_worksheet"] = worksheet_name
            record["__legacy_row"] = str(row_number)
            legacy_users.append(record)

    return legacy_users


def _match_user_identifier(user: dict[str, str], normalized: str) -> bool:
    return (
        clean_text(user.get("user_id", "")).casefold() == normalized
        or normalize_username(user.get("username", "")) == normalized
        or normalize_email(user.get("email", "")) == normalized
    )


def find_user(identifier: str) -> dict[str, str] | None:
    normalized = clean_text(identifier).casefold()
    if not normalized:
        return None

    # Current account database first.
    for user in get_all_users():
        if _match_user_identifier(user, normalized):
            return user

    # Cache-bypass retry: after approvals/creates the cached sheet read can be stale.
    try:
        get_all_users.clear()
    except Exception:
        pass
    for user in get_all_users():
        if _match_user_identifier(user, normalized):
            return user

    # Backward compatibility for accounts made before the Users worksheet
    # migration.  These are moved into Users after a successful login.
    for user in get_legacy_users():
        if _match_user_identifier(user, normalized):
            return user

    return None



def find_user_by_id(user_id: str) -> dict[str, str] | None:
    """Find a current account by its assigned unique User ID."""
    normalized_user_id = clean_text(user_id).casefold()
    if not normalized_user_id:
        return None

    for user in get_all_users():
        if clean_text(user.get("user_id")).casefold() == normalized_user_id:
            return user
    return None


def find_user_by_pmdc(pmdc_no: str) -> dict[str, str] | None:
    """Find a doctor account by its PMDC registration number."""
    target = normalize_pmdc(pmdc_no)
    if not target:
        return None
    for user in get_all_users():
        if normalize_pmdc(user.get("pmdc_no", "")) == target:
            return user
        # Backward compatibility: older doctor accounts used PMDC as username.
        if (
            clean_text(user.get("user_type", "")).casefold() == "doctor"
            and normalize_pmdc(user.get("username", "")) == target
        ):
            return user
    return None


def update_user_fields(user_id: str, fields: dict[str, str]) -> bool:
    """Update selected columns of an existing Users row (never touches passwords)."""
    try:
        import gspread

        worksheet = get_users_worksheet()
        user_id_cell = worksheet.find(clean_text(user_id), in_column=1)
        updates = [
            gspread.Cell(
                user_id_cell.row,
                USER_HEADERS.index(key) + 1,
                clean_text(value),
            )
            for key, value in fields.items()
            if key in USER_HEADERS
        ]
        if not updates:
            return False
        worksheet.update_cells(updates)
        _invalidate_sheet_cache(get_all_users, get_all_patients)
        return True
    except Exception:
        return False


def delete_user(user_id: str) -> bool:
    """Permanently remove one account from the Users sheet."""
    try:
        worksheet = get_users_worksheet()
        cell = worksheet.find(clean_text(user_id), in_column=1)
        if not cell or not cell.row:
            return False
        worksheet.delete_rows(int(cell.row))
        _invalidate_sheet_cache(get_all_users, get_all_patients)
        return True
    except Exception:
        return False


def _approved_login_for(user_id: str) -> dict[str, str]:
    """Login details saved on an approved registration request, if any."""
    wanted = clean_text(user_id).casefold()
    if not wanted:
        return {}
    try:
        records = list_registration_requests()
    except Exception:
        return {}
    for record in reversed(records):
        if clean_text(record.get("status")).casefold() != "approved":
            continue
        if clean_text(record.get("patient_id")).casefold() == wanted:
            return {
                "request_id": clean_text(record.get("request_id")),
                "username": clean_text(record.get("username")),
                "temp_password": clean_text(record.get("temp_password")),
                "phone": clean_text(record.get("phone")),
                "full_name": clean_text(record.get("full_name")),
            }
    return {}


def reset_password_by_user_id(
    user_id: str,
    account_identifier: str,
    new_password: str,
) -> None:
    """
    Reset a current account password after matching its unique User ID and
    the username/email already stored on that account.
    """
    user = find_user_by_id(user_id)
    if not user:
        raise ValueError("No account was found with that User ID.")

    normalized_identifier = account_identifier.strip().lower()
    username_matches = (
        normalize_username(user.get("username", "")) == normalized_identifier
    )
    email_matches = (
        normalize_email(user.get("email", "")) == normalized_identifier
    )
    if not (username_matches or email_matches):
        raise ValueError(
            "The username/email does not match the account for this User ID."
        )

    if len(new_password) < 8:
        raise ValueError("The new password must be at least 8 characters long.")

    password_hash, password_salt = hash_password(new_password)
    worksheet = get_users_worksheet()
    user_id_cell = worksheet.find(clean_text(user.get("user_id")), in_column=1)

    password_hash_column = USER_HEADERS.index("password_hash") + 1
    password_salt_column = USER_HEADERS.index("password_salt") + 1
    worksheet.update_cell(user_id_cell.row, password_hash_column, password_hash)
    worksheet.update_cell(user_id_cell.row, password_salt_column, password_salt)
    _invalidate_sheet_cache(get_all_users)

def migrate_legacy_user(
    user: dict[str, str],
    selected_user_type: str = "",
    selected_other_type: str = "",
) -> dict[str, str]:
    """Move a successfully authenticated legacy account into the Users sheet."""
    if not user.get("__legacy_worksheet"):
        return user

    worksheet = get_users_worksheet()
    existing_users = get_all_users()

    legacy_email = normalize_email(user.get("email", ""))
    legacy_username = normalize_username(user.get("username", ""))

    # If another run already migrated it, use that canonical row.
    for existing in existing_users:
        if legacy_username and normalize_username(existing.get("username", "")) == legacy_username:
            return existing
        if legacy_email and normalize_email(existing.get("email", "")) == legacy_email:
            return existing

    user_id = clean_text(user.get("user_id"))
    used_ids = {clean_text(item.get("user_id")).casefold() for item in existing_users}
    if not user_id or user_id.casefold() in used_ids:
        user_id = generate_unique_user_id(existing_users, clean_text(user.get("user_type")) or "Patient")

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    saved_user_type = clean_text(user.get("user_type")) or clean_text(selected_user_type)
    saved_other_type = clean_text(user.get("other_user_type"))
    if saved_user_type == "Others" and not saved_other_type:
        saved_other_type = clean_text(selected_other_type)

    migrated = {
        "user_id": user_id,
        "full_name": clean_text(user.get("full_name")),
        "email": legacy_email,
        "username": legacy_username,
        "password_hash": clean_text(user.get("password_hash")),
        "password_salt": clean_text(user.get("password_salt")),
        "created_at": clean_text(user.get("created_at")) or now,
        "last_login": now,
        "user_type": saved_user_type,
        "other_user_type": saved_other_type,
        "age": clean_text(user.get("age")),
        "gender": clean_text(user.get("gender")),
        "date_of_birth": clean_text(user.get("date_of_birth")),
        "contact_info": clean_text(user.get("contact_info")),
        "cnic_id": clean_text(user.get("cnic_id")),
        "profile_photo": clean_text(user.get("profile_photo")),
    }

    worksheet.append_row(
        [migrated.get(header, "") for header in USER_HEADERS],
        value_input_option="RAW",
    )
    _invalidate_sheet_cache(get_all_users, get_all_patients)
    return migrated


def create_user(
    full_name: str,
    email: str,
    username: str,
    password: str,
    user_type: str,
    gender: str,
    other_user_type: str = "",
    profile: dict[str, str] | None = None,
) -> dict[str, str]:
    worksheet = get_users_worksheet()

    normalized_email = normalize_email(email)
    normalized_username = normalize_username(username)
    normalized_user_type = clean_text(user_type)
    normalized_other_type = (
        clean_text(other_user_type) if normalized_user_type == "Others" else ""
    )

    # Keep ID allocation and account insertion together inside this process so
    # two simultaneous sign-ups cannot receive the same readable ID.
    with USER_ID_LOCK:
        users = get_all_users()

        for existing_user in users:
            if normalize_email(existing_user.get("email", "")) == normalized_email:
                raise ValueError("An account with this email already exists.")
            if normalize_username(existing_user.get("username", "")) == normalized_username:
                raise ValueError("This username is already taken.")

        user_id = generate_unique_user_id(users, normalized_user_type)
        password_hash, password_salt = hash_password(password)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # Accept the optional profile fields in the same append, so approval does
    # not have to make extra reads/writes to fill them in afterwards.
    row_map = {
        header: clean_text((profile or {}).get(header))
        for header in USER_HEADERS
    }
    row_map.update(
        {
            "user_id": user_id,
            "full_name": full_name.strip(),
            "email": normalized_email,
            "username": normalized_username,
            "password_hash": password_hash,
            "password_salt": password_salt,
            "created_at": now,
            "last_login": now,
            "user_type": normalized_user_type,
            "other_user_type": normalized_other_type,
            "gender": clean_text(gender),
            "clinic_id": clean_text(row_map.get("clinic_id")) or DEFAULT_CLINIC_ID,
        }
    )
    row = [row_map[header] for header in USER_HEADERS]

    with USER_ID_LOCK:
        # Recheck immediately before writing in case this function is changed
        # later to do more work between ID generation and insertion.
        current_ids = {
            clean_text(user.get("user_id")).casefold()
            for user in get_all_users()
        }
        if user_id.casefold() in current_ids:
            user_id = generate_unique_user_id(get_all_users(), normalized_user_type)
            row[0] = user_id
        _call_with_retry(
            lambda: worksheet.append_row(row, value_input_option="RAW"),
            attempts=3,
            base_delay=1.0,
            label="create user",
        )

    _invalidate_sheet_cache(get_all_users, get_all_patients)
    return {
        key: value
        for key, value in row_map.items()
        if key not in {"password_hash", "password_salt"}
    } | {"user_id": user_id}


def update_last_login(user_id: str) -> None:
    """Update the user's last login time. Login still works if this update fails."""
    try:
        worksheet = get_users_worksheet()
        user_id_cell = worksheet.find(user_id, in_column=1)
        last_login_column = USER_HEADERS.index("last_login") + 1
        worksheet.update_cell(
            user_id_cell.row,
            last_login_column,
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
    except Exception:
        pass


def _clear_public_signup_popup_state() -> None:
    """Signup and account-detail popups must never follow a user into the app."""
    for _key in list(st.session_state.keys()):
        _name = str(_key)
        if (
            _name.endswith("_last_registration_request")
            or _name.endswith("_request_dialog_open")
            or _name == "account_detail_user_id"
            or _name.endswith("_last_web_clinic_booking")
            or _name.endswith("_web_clinic_booking_dialog_open")
        ):
            st.session_state.pop(_key, None)


def save_login_session(user: dict[str, str]) -> None:
    st.session_state.logged_in = True
    _clear_public_signup_popup_state()
    st.session_state.current_user = {
        key: clean_text(user.get(key, ""))
        for key in [
            "user_id",
            "full_name",
            "email",
            "username",
            "user_type",
            "other_user_type",
            "age",
            "gender",
            "date_of_birth",
            "contact_info",
            "cnic_id",
            "profile_photo",
            "pmdc_no",
            "clinic_id",
            "clinic_name",
            "owner_name",
            "clinic_type",
            "clinic_services",
            "clinic_registration_no",
            "clinic_doctors_count",
            "address",
        ]
    }
    st.session_state.active_page = (
        "clinic_dashboard"
        if is_clinic_user_type(user.get("user_type", ""))
        else "dashboard"
    )


def update_user_profile(user_id: str, profile: dict[str, str]) -> dict[str, str]:
    """Update editable profile fields while keeping the assigned User ID fixed."""
    import gspread

    worksheet = get_users_worksheet()
    user_id_cell = worksheet.find(user_id, in_column=1)
    editable_fields = [
        "full_name",
        "email",
        "age",
        "gender",
        "date_of_birth",
        "contact_info",
        "cnic_id",
        "profile_photo",
        "address",
        "blood_group",
        "emergency_contact_name",
        "emergency_contact_phone",
    ]

    updates = [
        gspread.Cell(
            user_id_cell.row,
            USER_HEADERS.index(field) + 1,
            clean_text(profile.get(field, "")),
        )
        for field in editable_fields
    ]
    worksheet.update_cells(updates)
    _invalidate_sheet_cache(get_all_users, get_all_patients)

    updated_user = next(
        (
            user for user in get_all_users()
            if clean_text(user.get("user_id")).casefold() == user_id.casefold()
        ),
        None,
    )
    if not updated_user:
        raise ValueError("The updated user account could not be reloaded.")
    return updated_user


def save_profile_photo(user_id: str, uploaded_file) -> str:
    """Validate and save a profile image locally; return its relative path."""
    if uploaded_file is None:
        return ""

    allowed_types = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
    }
    suffix = allowed_types.get(clean_text(uploaded_file.type).lower())
    file_bytes = uploaded_file.getvalue()

    if suffix is None:
        raise ValueError("Profile photo must be a JPG, PNG, or WEBP image.")
    if len(file_bytes) > 5 * 1024 * 1024:
        raise ValueError("Profile photo must be 5 MB or smaller.")

    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", user_id)
    for old_file in PROFILE_PHOTO_DIR.glob(f"{safe_id}.*"):
        try:
            old_file.unlink()
        except OSError:
            pass

    destination = PROFILE_PHOTO_DIR / f"{safe_id}{suffix}"
    destination.write_bytes(file_bytes)
    return str(destination.relative_to(BASE_DIR)).replace("\\", "/")


def profile_photo_path(user: dict[str, str]) -> Path:
    saved_path = clean_text(user.get("profile_photo"))
    if saved_path:
        candidate = (BASE_DIR / saved_path).resolve()
        try:
            candidate.relative_to(BASE_DIR.resolve())
            if candidate.is_file():
                return candidate
        except ValueError:
            pass

    normalized_gender = clean_text(user.get("gender")).casefold()
    if normalized_gender == "female":
        return DEFAULT_FEMALE_PROFILE_FILE
    if normalized_gender == "other":
        return DEFAULT_OTHER_PROFILE_FILE
    return DEFAULT_MALE_PROFILE_FILE


def login_page() -> None:
    # UI VERSION: USER_TYPE_INSIDE_LOGIN_FORM_V3
    left, center, right = st.columns([0.65, 1.35, 1.0], gap="large")

    with center:
        st.markdown(flip_logo_html(140), unsafe_allow_html=True)
        st.markdown("<h1 class='login-title'>Integrated Health Services (IHS) | Sehat Plus</h1>", unsafe_allow_html=True)
        st.markdown(
            "<p class='login-subtitle'>Sign in with the username and password issued by your clinic or administrator.</p>",
            unsafe_allow_html=True,
        )

        sheet_ready, sheet_error = google_sheet_ready()
        if not sheet_ready:
            st.error("Google Sheets connection/setup failed.")
            st.info(
                "The app found its local Google Sheets configuration, but could not "
                "finish opening or preparing the user database. See the exact cause below."
            )
            with st.expander("Technical error", expanded=True):
                st.code(sheet_error)
            st.stop()

        login_tab, signup_tab = st.tabs(["Log in", "Sign up / Registration"])

        with login_tab:
            with st.form("login_form", clear_on_submit=False):
                login_user_type = st.selectbox(
                    "User type",
                    USER_TYPE_OPTIONS,
                    key="login_user_type",
                )

                login_other_user_type = ""
                if login_user_type == "Others":
                    login_other_user_type = st.text_input(
                        "Specify user type",
                        placeholder="Enter your user type",
                        key="login_other_user_type",
                    )

                # Accounts are linked to IHS Smart Clinic automatically; no
                # clinic selection is required at sign-in.
                login_clinic_id = DEFAULT_CLINIC_ID

                identifier = st.text_input(
                    "Username, email, or User ID",
                    placeholder="Enter username, email, or User ID (e.g. C-1001)",
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter password",
                )
                submitted = st.form_submit_button("Log in", use_container_width=True)

            if submitted:
                if not identifier.strip() or not password:
                    st.warning("Enter your username/email and password.")
                else:
                    try:
                        user = find_user(identifier)
                        password_is_valid = bool(user) and password_matches(
                            password,
                            user.get("password_hash", ""),
                            user.get("password_salt", ""),
                        )

                        saved_user_type = clean_text(user.get("user_type", "")) if user else ""
                        saved_other_type = clean_text(user.get("other_user_type", "")) if user else ""

                        # Existing accounts created before this update may have no saved type.
                        # Clinic labels can differ slightly (for example "Clinic"
                        # vs "Smart Clinic"), so treat them as the same role.
                        type_is_valid = (
                            not saved_user_type
                            or saved_user_type == login_user_type
                            or (
                                is_clinic_user_type(saved_user_type)
                                and is_clinic_user_type(login_user_type)
                            )
                        )
                        if login_user_type == "Others" and saved_user_type:
                            type_is_valid = (
                                type_is_valid
                                and bool(login_other_user_type.strip())
                                and saved_other_type.lower() == login_other_user_type.strip().lower()
                            )

                        if password_is_valid and type_is_valid:
                            if login_user_type == "Patient" and login_clinic_id:
                                saved_clinic = clean_text(user.get("clinic_id"))
                                if (
                                    saved_clinic
                                    and saved_clinic.casefold() != login_clinic_id.casefold()
                                ):
                                    st.error(
                                        "This account belongs to "
                                        + clinic_name(saved_clinic)
                                        + ". Select the correct clinic and try again."
                                    )
                                    st.stop()
                                if not saved_clinic:
                                    update_user_fields(
                                        user.get("user_id", ""),
                                        {"clinic_id": login_clinic_id},
                                    )
                                    user["clinic_id"] = login_clinic_id

                            # Old releases stored accounts in a different worksheet.
                            # After the password is verified, migrate that account into
                            # the current Users worksheet automatically.
                            user = migrate_legacy_user(
                                user,
                                selected_user_type=login_user_type,
                                selected_other_type=login_other_user_type,
                            )
                            save_login_session(user)
                            update_last_login(user.get("user_id", ""))
                            st.rerun()
                        elif password_is_valid and not type_is_valid:
                            st.error("The selected user type does not match this account.")
                        else:
                            if not user:
                                st.error(
                                    "Account not found. Check the username/email/User ID and selected user type. "
                                    "For newly approved clinic/doctor accounts, use the username shown in admin "
                                    "approval (or the Clinic/Doctor ID). If this is an older account, make sure the "
                                    'original "User Registration Responses" worksheet is still in the same Google spreadsheet.'
                                )
                            else:
                                st.error("Incorrect username, email, or password.")
                    except Exception as error:
                        st.error("Login could not be checked because Google Sheets is unavailable.")
                        with st.expander("Technical error"):
                            st.code(str(error))


        st.markdown("<div style='height: 0.35rem'></div>", unsafe_allow_html=True)
        st.markdown(
            """
            <style>
            .st-key-reset_password_block details {
                background-color: #DEE0E4 !important;
                border-color: #BFC3C9 !important;
            }
            .st-key-reset_password_block details > summary {
                background-color: #DEE0E4 !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        with st.container(key="reset_password_block"):
            with st.expander("Forgot password? Reset it here", expanded=False):
                st.caption(
                    "Use your unique User ID and the username or email already linked "
                    "to your account to choose a new password."
                )
                with st.form("reset_password_form", clear_on_submit=True):
                    reset_user_id = st.text_input(
                        "Unique User ID",
                        placeholder="Example: P-1001",
                        key="reset_user_id",
                    )
                    reset_identifier = st.text_input(
                        "Registered username or email",
                        placeholder="Enter the username or email on this account",
                        key="reset_identifier",
                    )
                    reset_new_password = st.text_input(
                        "New password",
                        type="password",
                        placeholder="Minimum 8 characters",
                        key="reset_new_password",
                    )
                    reset_confirm_password = st.text_input(
                        "Confirm new password",
                        type="password",
                        placeholder="Re-enter the new password",
                        key="reset_confirm_password",
                    )
                    reset_submitted = st.form_submit_button(
                        "Reset password",
                        use_container_width=True,
                    )

                if reset_submitted:
                    if (
                        not reset_user_id.strip()
                        or not reset_identifier.strip()
                        or not reset_new_password
                        or not reset_confirm_password
                    ):
                        st.warning("Complete all password reset fields.")
                    elif reset_new_password != reset_confirm_password:
                        st.error("The new passwords do not match.")
                    elif len(reset_new_password) < 8:
                        st.warning("The new password must be at least 8 characters long.")
                    else:
                        try:
                            reset_password_by_user_id(
                                reset_user_id,
                                reset_identifier,
                                reset_new_password,
                            )
                            st.success(
                                "Password reset successfully. You can now log in with "
                                "your new password."
                            )
                        except ValueError as error:
                            st.error(str(error))
                        except Exception as error:
                            st.error(
                                "Password reset could not be completed because the "
                                "user database is unavailable."
                            )
                            with st.expander("Technical error"):
                                st.code(str(error))



        with signup_tab:
            st.markdown(
                """
                <style>
                    .st-key-signup_pricing_card {
                        background: #ffffff !important;
                        background-color: #ffffff !important;
                        border-radius: 16px !important;
                        padding: 12px 14px !important;
                        border: 1px solid #e5e7eb !important;
                        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05) !important;
                    }
                </style>
                """,
                unsafe_allow_html=True,
            )
            with st.container(border=True, key="signup_pricing_card"):
                st.markdown(
                    """
                    <div style="background:#ffffff; padding:6px 4px 4px 4px;">
                        <div style="font-weight:800; color:#92400e; text-transform:uppercase; font-size:0.72rem; letter-spacing:.08em;">Signup &amp; Registration</div>
                        <div style="font-size:1.15rem; font-weight:800; color:#0f172a; margin:4px 0 6px 0;">Patient Registration; <span style="color:#b45309;">Rs. 280</span> <span style="font-size:0.75rem; font-weight:600; color:#64748b;">one time only</span></div>
                        <div style="font-size:0.78rem; color:#78350f; line-height:1.5; margin-bottom:6px;">
                            Each patient registers at Rs. 280. After registration, service unlock charges apply.
                            Transfer Rs. 280 to the bank account shown after submission, then upload the receipt
                            for confirmation (or send it on WhatsApp) with the reference shown; the clinic
                            verifies and creates your login.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="ihs-menu-marker"></div>'
                    '<div style="font-size:0.9rem; font-weight:800; color:#0f172a; margin:2px 0 6px 0; border-bottom:1px solid #eef2f7; padding-bottom:6px;">Registration Fee</div>',
                    unsafe_allow_html=True,
                )
                reg_cols = st.columns([4, 2, 1.4])
                with reg_cols[0]:
                    st.markdown(
                        '<div style="font-weight:700;color:#0f172a;font-size:0.92rem;">Entry / registration</div>'
                        '<div style="font-size:0.72rem;color:#64748b;">One-time, on signup with the clinic</div>',
                        unsafe_allow_html=True,
                    )
                with reg_cols[1]:
                    st.markdown(
                        '<div style="font-weight:800;color:#0f172a;font-size:0.95rem;text-align:right;">Rs. 280</div>',
                        unsafe_allow_html=True,
                    )
                with reg_cols[2]:
                    st.caption("Pay after submitting")
                st.markdown(
                    '<div style="height:1px; background:#eef2f7; margin:12px 0 2px 0;"></div>',
                    unsafe_allow_html=True,
                )
                render_public_patient_registration("signup_tab")


        # Restore the original SMILE banner below the login panel.
        if SMILE_BANNER_FILE.exists():
            smile_banner_data = base64.b64encode(
                SMILE_BANNER_FILE.read_bytes()
            ).decode("ascii")
            st.markdown(
                f"""
                <div class="login-smile-banner">
                    <img src="data:image/png;base64,{smile_banner_data}" alt="SMILE - Care of Smart Clinic">
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Restore the original IHS Solutions side menu.
    with right:
        with st.container(border=True, height=575):
            st.markdown(
                "<div class='ihs-menu-marker'></div>"
                "<div class='module-menu-heading'>IHS Solutions Menu</div>"
                "<div class='module-menu-subtitle'>Standalone modules</div>",
                unsafe_allow_html=True,
            )

            menu_items = [
                ("Smart Clinic", "menu-color-3"),
                ("Nutrition Advisor", "menu-color-1"),
                ("Medication Safety Assistant", "menu-color-2"),
                ("Early Warning System", "menu-color-3"),
                ("Patient Experience", "menu-color-4"),
                ("AI Models / Data Pipeline", "menu-color-5"),
                ("Infection Control Voice Bot", "menu-color-6"),
                ("Patient Fall Detection Alerts", "menu-color-7"),
                ("Workforce Monitoring / Optimization", "menu-color-9"),
                ("Personalized Pain Relief Agent", "menu-color-10"),
                ("Smart Consent", "menu-color-11"),
                ("Smart Clinics Command Center", "menu-color-12"),
                ("IHS Channel Partners", "menu-color-13"),
                ("Health-Tech Marketplace", "menu-color-14"),
                ("Get Insured", "menu-color-15"),
            ]

            if "login_selected_module" not in st.session_state:
                st.session_state.login_selected_module = "Smart Clinic"

            for menu_label, color_class in menu_items:
                with st.container():
                    st.markdown(
                        f"<span class='{color_class}' style='display:none'></span>",
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        menu_label,
                        key=f"login_menu_{re.sub(r'[^a-z0-9]+', '_', menu_label.lower()).strip('_')}",
                        use_container_width=True,
                    ):
                        st.session_state.login_selected_module = menu_label

            st.markdown(
                f"<div class='module-menu-selected'>Selected: "
                f"{st.session_state.login_selected_module}</div>",
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------
# Pricing plans (client fee table: Patient / Clinic / Doctor)
# IHS takes 20% of each doctor consultation fee; clinic pays IHS
# for patient-side services. Doctors/Smart Clinics join free on
# trial (1-6 months) and pay later (TBD).
# ---------------------------------------------------------
IHS_DOCTOR_FEE_COMMISSION = 0.20

PRICING_PLANS = {
    "patient": [
        ("Entry / registration", "One-time, on signup with the clinic", 280, "registration"),
        ("Screening & medical record", "Vitals, history, baseline record", 560, "screening"),
        ("Full initial diagnostics", "Full AI diagnostic report", 840, "full_diagnostics"),
        ("Specialty diagnostics", "Heart, stroke, breast, etc.", 840, "specialty_diagnostics"),
        ("Appointment booking", "Book a doctor consultation", 560, "appointment_booking"),
        ("Doctor consultation; GP", "Chat / Telephonic / Video / In-patient / Home visit", 1000, "doctor_gp"),
        ("Doctor consultation; Specialist", "Chat / Telephonic / Video / In-patient / Home visit", 2500, "doctor_specialist"),
    ],
    "clinic": [
        ("Clinic registration (100 patient slots)", "Rs. 14,000 registration; includes 100 patient slots", 14000, "clinic_slot_bundle"),
        ("Services unlock (100 patients)", "Rs. 28,000 after registration; usage limit to be confirmed", 28000, "clinic_records_bundle"),
        ("Full initial diagnostics / patient", "Clinic pays IHS (20% revenue share applies)", 560, "clinic_diagnostics"),
        ("Specialty diagnostics / patient", "Clinic pays IHS (20% revenue share applies)", 560, "clinic_specialty_diagnostics"),
        ("Appointment booking / patient", "Clinic pays IHS (20% revenue share applies)", 280, "clinic_appointment_booking"),
        ("GP consultation / patient", "Clinic shares 20% revenue with IHS", 1000, "clinic_doctor_gp"),
        ("Specialist consultation / patient", "Clinic shares 20% revenue with IHS", 2500, "clinic_doctor_specialist"),
    ],
    "doctor": [
        ("Doctor signup", "Free for some time; 30% revenue share with IHS", 0, "doctor_signup_trial"),
        ("Full initial AI diagnostics / patient", "Charged after trial period ends", 560, "doctor_ai_diagnostics"),
        ("Specialty AI diagnostics / patient", "Charged after trial period ends", 560, "doctor_specialty_diagnostics"),
        ("Appointment booking", "30% of the consultation fee shared with IHS", 0, "doctor_appointment_booking"),
    ],
}

PRICING_PLAN_NAMES = {
    "patient": "Patient",
    "clinic": "Clinic (100-slot bundle)",
    "doctor": "Doctor",
}


def _plan_reference(key: str) -> str:
    ref_key = f"plan_ref_{key}"
    ref = st.session_state.get(ref_key)
    if not ref:
        import time
        ref = f"IHS-{int(time.time() * 1000) % 1000000000:09d}"
        st.session_state[ref_key] = ref
    return ref


def _current_user_id() -> str:
    user = st.session_state.get("current_user", {}) or {}
    return clean_text(user.get("user_id")) if isinstance(user, dict) else ""


@st.dialog("Payment", width="medium")
def render_plan_payment_details(item: tuple, tab: str, context: str) -> None:
    label, note, price, service_key = item
    ref = _plan_reference(service_key + "_" + tab)
    user_id = _current_user_id()
    wa_message = _wa_receipt_message(user_id, label, price, ref)
    st.markdown(
        f"""
        <div style="border:1px solid #e2e8f0; border-radius:14px; padding:14px 16px;
                    background:#ffffff; max-width:560px; margin:6px 0 14px 0;
                    box-shadow:0 8px 24px rgba(15,23,42,.08);">
          <div style="font-weight:800; font-size:1rem; color:#0f172a;">Pay for: {label}</div>
          <div style="font-size:1.5rem; font-weight:800; color:#0f172a; margin:6px 0;">PKR {price:,}</div>
          <div style="font-size:0.82rem; color:#64748b;">Reference: <b>{ref}</b></div>
          <div style="margin-top:8px; font-size:0.82rem; color:#0f172a; line-height:1.6;">
            Bank: <b>{BANK_DETAILS['bank']}</b><br/>
            A/C Title: <b>{BANK_DETAILS['account_title']}</b><br/>
            A/C No: <b>{BANK_DETAILS['account_number']}</b><br/>
            IBAN: <b>{BANK_DETAILS['iban']}</b>
          </div>
          <div style="margin-top:8px; font-size:0.8rem; color:#b45309; background:#fffbeb;
                      border:1px solid #fde68a; border-radius:8px; padding:6px 8px;">
            Pay by bank transfer and quote this reference; then upload the receipt below for
            confirmation (or send it on WhatsApp). No service activates without the receipt.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    button_cols = st.columns([1, 1])
    with button_cols[0]:
        st.link_button("📲 Send on WhatsApp", _wa_link(wa_message), use_container_width=True)
    with button_cols[1]:
        if user_id:
            if st.button("✅ I have paid", key=f"paid_{tab}_{service_key}",
                         use_container_width=True, type="primary"):
                ok = upsert_service_subscription(
                    patient_id=user_id,
                    patient_name=clean_text((st.session_state.get("current_user") or {}).get("name", ""))
                    or clean_text((st.session_state.get("current_user") or {}).get("full_name", "")),
                    service=service_key,
                    status="pending",
                    amount=str(price),
                    payment_reference=ref,
                    verified_by="patient-submitted",
                )
                if ok:
                    st.success("Payment noted (pending). Admin will verify and activate.")
                else:
                    st.error("Could not record the payment (Google Sheets unreachable). Try again.")

    st.divider()
    st.markdown("##### Payment receipt")
    st.caption(
        "Upload your bank-transfer receipt here any time; it is attached to "
        "this payment record so the clinic can verify it."
    )
    render_receipt_uploader(service_key, label, price, ref)


def render_pricing_plans(context: str = "login") -> None:
    st.markdown(
        """
        <style>
            .plans-card {
                border: 1px solid rgba(15, 23, 42, 0.12);
                border-radius: 18px;
                padding: 16px 18px;
                background: #ffffff;
                box-shadow: 0 12px 30px rgba(15, 23, 42, 0.08);
                margin-top: 0.5rem;
            }
            .plans-card h2 {
                font-size: 1.25rem; margin: 0 0 2px 0; color: #0f172a;
                font-weight: 800; letter-spacing: 0.01em;
            }
            .plans-card .plans-sub {
                font-size: 0.78rem; color: #64748b; margin-bottom: 8px;
            }
            .plan-row {
                display: grid;
                grid-template-columns: 4fr 2fr 1fr;
                gap: 10px; align-items: center;
                padding: 8px 10px;
                border-bottom: 1px solid #eef2f7;
            }
            .plan-row:last-of-type { border-bottom: none; }
            .plan-row .plan-name { font-weight: 700; color: #0f172a; font-size: 0.92rem; }
            .plan-row .plan-note { font-size: 0.72rem; color: #64748b; }
            .plan-row .plan-price { font-weight: 800; color: #0f172a; font-size: 0.95rem; text-align: right; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="plans-card"><h2>Pricing plans (PKR)</h2>'
        '<div class="plans-sub">Choose a tab for Patient, Clinic or Doctor pricing, then press Pay for the service you want.</div>',
        unsafe_allow_html=True,
    )
    tabs = st.tabs(["Patient", "Clinic", "Doctor"])
    for tab_name, column in zip(["patient", "clinic", "doctor"], tabs):
        with column:
            rows = PRICING_PLANS[tab_name]
            trial_note = {
                "doctor": "Doctor signup is free for some time with 30% revenue share to IHS. AI services are charged after the trial period ends.",
                "clinic": "Clinic registration: Rs. 14,000 (100 patient slots). Services unlock: Rs. 28,000 after registration (usage limit to be confirmed). Clinic shares 20% revenue with IHS; each patient Rs. 280 registration also adds to IHS revenue.",
                "patient": "Each patient registers at Rs. 280. Service unlock charges apply after registration.",
            }.get(tab_name, "")
            if trial_note:
                st.caption(trial_note)
            st.markdown('<div>', unsafe_allow_html=True)
            for label, note, price, service_key in rows:
                price_text = f"Rs. {price:,}" if price else "TBD / 30% of fee"
                cols = st.columns([4, 2, 1.4])
                cols[0].markdown(
                    f'<div class="plan-name">{label}</div>'
                    f'<div class="plan-note">{note}</div>',
                    unsafe_allow_html=True,
                )
                cols[1].markdown(f'<div class="plan-price">{price_text}</div>',
                                 unsafe_allow_html=True)
                if price > 0:
                    if cols[2].button("Pay", key=f"payplan_{tab_name}_{service_key}",
                                      use_container_width=True):
                        st.session_state["paying_for"] = (tab_name,
                            (label, note, price, service_key))
                else:
                    cols[2].caption("Free / share")
            st.markdown("</div>", unsafe_allow_html=True)

            selected = st.session_state.get("paying_for")
            if selected and selected[0] == tab_name:
                render_plan_payment_details(selected[1], tab_name, context)
    st.markdown("</div>", unsafe_allow_html=True)


def top_navigation(title: str) -> None:
    title_column, user_column, button_column = st.columns([4.2, 1.4, 1])

    with title_column:
        logo_img = (
            f"<img src='data:image/gif;base64,{FLIP_LOGO_DATA}' alt='IHS' "
            "style='width:50px;height:50px;object-fit:contain;'>"
        ) if FLIP_LOGO_DATA else ""
        heading = f"<h3 style='margin:0;'>{title}</h3>" if title else ""
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:10px;'>{logo_img}{heading}</div>",
            unsafe_allow_html=True,
        )

    with user_column:
        display_name = st.session_state.current_user.get("full_name", "User")
        st.caption(f"Signed in as {display_name}")

    with button_column:
        if st.button("Log out", use_container_width=True):
            st.session_state.logged_in = False
            _clear_public_signup_popup_state()
            st.session_state.current_user = {}
            st.session_state.active_page = "dashboard"
            st.rerun()


def tool_card(
    icon: str,
    title: str,
    description: str,
    ready: bool = False,
    icon_image=None,
) -> None:
    status_class = "status-ready" if ready else "status-soon"
    status_text = "Ready" if ready else "Coming soon"

    icon_html = icon
    if icon_image is not None and icon_image.is_file():
        encoded_icon = base64.b64encode(icon_image.read_bytes()).decode("ascii")
        icon_html = (
            f'<img src="data:image/png;base64,{encoded_icon}" '
            f'alt="{title} icon">'
        )

    st.markdown(
        f"""
        <div class="tool-card">
            <div class="tool-icon">{icon_html}</div>
            <div class="tool-title">{title}</div>
            <div class="tool-text">{description}</div>
            <span class="{status_class}">{status_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def current_user_is_doctor() -> bool:
    """Return True only when the signed-in account is registered as a doctor."""
    return clean_text(
        st.session_state.get("current_user", {}).get("user_type", "")
    ).casefold() == "doctor"


def current_user_is_clinic() -> bool:
    """Return True when the signed-in account is a clinic-style account."""
    return is_clinic_user_type(
        st.session_state.get("current_user", {}).get("user_type", "")
    )


def current_user_is_admin() -> bool:
    """Return True only when the signed-in account is registered as an admin."""
    return clean_text(
        st.session_state.get("current_user", {}).get("user_type", "")
    ).casefold() == "admin"



ALLERGIES_REFERENCE_PATH = BASE_DIR / "general_diagnostics" / "reference_data" / "allergies.json"
LAB_TESTS_REFERENCE_PATH = BASE_DIR / "general_diagnostics" / "reference_data" / "lab_tests.json"


@st.cache_data(show_spinner=False)
def load_allergy_reference_options() -> list[str]:
    """Load allergy names from the reference list (sourced from sourses/Alergies.xlsx)."""
    if not ALLERGIES_REFERENCE_PATH.exists():
        return []
    try:
        data = json.loads(ALLERGIES_REFERENCE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    options: list[str] = []
    seen: set[str] = set()
    for item in data:
        name = clean_text(item)
        if not name:
            continue
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        options.append(name)
    return options


@st.cache_data(show_spinner=False)
def load_lab_test_reference_map() -> dict[str, list[str]]:
    """Load exam/test names from the reference list (sourced from sourses/test.xlsx).
    Results are not in the list; patient/attendant enters them manually."""
    if not LAB_TESTS_REFERENCE_PATH.exists():
        return {}
    try:
        data = json.loads(LAB_TESTS_REFERENCE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict):
        return {}
    cleaned: dict[str, list[str]] = {}
    for exam, tests in data.items():
        exam_name = clean_text(exam)
        if not exam_name:
            continue
        names: list[str] = []
        seen: set[str] = set()
        if isinstance(tests, list):
            for t in tests:
                tname = clean_text(t)
                if not tname or tname.casefold() in {"nan", "none"}:
                    continue
                key = tname.casefold()
                if key in seen:
                    continue
                seen.add(key)
                names.append(tname)
        cleaned[exam_name] = names
    return dict(sorted(cleaned.items(), key=lambda kv: kv[0].casefold()))


def _read_lab_test_results_unlocked() -> dict:
    LAB_TEST_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not LAB_TEST_RESULTS_FILE.is_file():
        return {}
    try:
        records = json.loads(LAB_TEST_RESULTS_FILE.read_text(encoding="utf-8"))
        return records if isinstance(records, dict) else {}
    except Exception:
        return {}


def load_lab_test_results(user_id: str) -> dict[str, dict[str, dict[str, str]]]:
    patient_key = clean_text(user_id)
    if not patient_key:
        return {}
    with LAB_TEST_RESULTS_LOCK:
        records = _read_lab_test_results_unlocked()
        saved = records.get(patient_key, {})
    if not isinstance(saved, dict):
        return {}
    out: dict[str, dict[str, dict[str, str]]] = {}
    for exam, tests in saved.items():
        exam_name = clean_text(exam)
        if not exam_name or not isinstance(tests, dict):
            continue
        exam_out: dict[str, dict[str, str]] = {}
        for test_name, payload in tests.items():
            tname = clean_text(test_name)
            if not tname:
                continue
            if isinstance(payload, dict):
                val = clean_text(payload.get("value"))
                updated_at = clean_text(payload.get("updated_at"))
            else:
                val = clean_text(payload)
                updated_at = ""
            if val:
                exam_out[tname] = {"value": val, "updated_at": updated_at}
        if exam_out:
            out[exam_name] = dict(sorted(exam_out.items(), key=lambda kv: kv[0].casefold()))
    return dict(sorted(out.items(), key=lambda kv: kv[0].casefold()))


def save_lab_test_results(user_id: str, results: dict) -> None:
    patient_key = clean_text(user_id)
    if not patient_key:
        raise ValueError("A valid signed-in user ID is required.")
    clean_results: dict[str, dict[str, dict[str, str]]] = {}
    for exam, tests in (results or {}).items():
        exam_name = clean_text(exam)
        if not exam_name or not isinstance(tests, dict):
            continue
        clean_tests: dict[str, dict[str, str]] = {}
        for test_name, payload in tests.items():
            tname = clean_text(test_name)
            if not tname:
                continue
            if isinstance(payload, dict):
                val = clean_text(payload.get("value"))
                updated_at = clean_text(payload.get("updated_at"))
            else:
                val = clean_text(payload)
                updated_at = ""
            if val:
                clean_tests[tname] = {
                    "value": val,
                    "updated_at": updated_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
        if clean_tests:
            clean_results[exam_name] = dict(sorted(clean_tests.items(), key=lambda kv: kv[0].casefold()))
    with LAB_TEST_RESULTS_LOCK:
        records = _read_lab_test_results_unlocked()
        records[patient_key] = clean_results
        tmp = LAB_TEST_RESULTS_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(LAB_TEST_RESULTS_FILE)


def _split_allergy_entries(value: object) -> list[str]:
    """Split a stored allergy string into individual entries."""
    items: list[str] = []
    seen: set[str] = set()
    for raw in str(value or "").replace(";", ",").replace("\n", ",").split(","):
        name = clean_text(raw)
        if not name:
            continue
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        items.append(name)
    return items


def _parse_saved_allergies(value: object, options: list[str]) -> tuple[list[str], str]:
    """Split saved allergies into known selections and custom/other entries."""
    option_lookup = {clean_text(option).casefold(): option for option in options}
    selected: list[str] = []
    other: list[str] = []
    selected_seen: set[str] = set()
    other_seen: set[str] = set()
    for item in _split_allergy_entries(value):
        key = item.casefold()
        matched = option_lookup.get(key)
        if matched:
            if key not in selected_seen:
                selected_seen.add(key)
                selected.append(matched)
            continue
        if key not in other_seen:
            other_seen.add(key)
            other.append(item)
    return selected, ", ".join(other)


def _merge_allergy_values(selected_items: list[str], other_text: object) -> str:
    """Combine selected allergies and custom entries into the stored string."""
    merged: list[str] = []
    seen: set[str] = set()
    for raw in [*(selected_items or []), *str(other_text or "").replace(";", ",").split(",")]:
        name = clean_text(raw)
        if not name:
            continue
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        merged.append(name)
    return ", ".join(merged)


def _medical_history_defaults() -> dict:
    """Return a new blank medical-history record."""
    return {
        "conditions": "",
        "past_events": "",
        "current_medications": "",
        "past_medications": "",
        "allergies": "",
        "family_history": "",
        "smoking": "Never smoked",
        "alcohol_use": "None",
        "exercise_level": "Low",
        "diet": "",
        "sleep_pattern": "",
        "vaccination_history": "",
        "pregnancy_history": "",
        "blood_transfusion_history": "",
        "mental_health_history": "",
        "implanted_device": "",
        "other_information": "",
        "updated_at": "",
    }


def _read_medical_history_records_unlocked() -> dict:
    """Read saved records and migrate an older local file once if present."""
    MEDICAL_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Automatically migrate medical history saved by an older build
    # when that older data file is present beside app.py.
    if not MEDICAL_HISTORY_FILE.is_file() and LEGACY_MEDICAL_HISTORY_FILE.is_file():
        try:
            legacy_records = json.loads(
                LEGACY_MEDICAL_HISTORY_FILE.read_text(encoding="utf-8")
            )
            if isinstance(legacy_records, dict):
                temp_file = MEDICAL_HISTORY_FILE.with_suffix(".json.tmp")
                temp_file.write_text(
                    json.dumps(legacy_records, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                temp_file.replace(MEDICAL_HISTORY_FILE)
        except (OSError, ValueError, TypeError):
            pass

    if not MEDICAL_HISTORY_FILE.is_file():
        return {}

    try:
        records = json.loads(MEDICAL_HISTORY_FILE.read_text(encoding="utf-8"))
        return records if isinstance(records, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def load_medical_history(user_id: str) -> dict:
    """Load the latest permanently saved history for one patient."""
    history = _medical_history_defaults()
    patient_key = clean_text(user_id)
    if not patient_key:
        return history

    with MEDICAL_HISTORY_LOCK:
        records = _read_medical_history_records_unlocked()
        saved = records.get(patient_key, {})

    if isinstance(saved, dict):
        for key in history:
            if key in saved:
                history[key] = clean_text(saved.get(key))

    return history


def load_latest_diagnostic_report(user_id: str) -> dict:
    """Load the latest saved diagnostic report for one patient."""
    default = {
        "report_content": "",
        "generated_at": "",
        "patient_info": {},
    }
    try:
        if DIAGNOSTIC_REPORTS_FILE.is_file():
            records = json.loads(DIAGNOSTIC_REPORTS_FILE.read_text(encoding="utf-8"))
            saved = records.get(clean_text(user_id), {})
            if isinstance(saved, dict):
                default.update(saved)
    except (OSError, ValueError, TypeError):
        pass
    return default


def save_latest_diagnostic_report(
    user_id: str,
    report_content: str,
    patient_info: dict,
) -> None:
    """Persist the newest diagnostic report for a patient."""
    patient_key = clean_text(user_id)
    if not patient_key:
        return

    records = {}
    try:
        if DIAGNOSTIC_REPORTS_FILE.is_file():
            loaded = json.loads(DIAGNOSTIC_REPORTS_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                records = loaded
    except (OSError, ValueError, TypeError):
        records = {}

    records[patient_key] = {
        "report_content": str(report_content),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "patient_info": {
            key: clean_text(value)
            for key, value in patient_info.items()
        },
    }

    temporary_file = DIAGNOSTIC_REPORTS_FILE.with_suffix(".json.tmp")
    temporary_file.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_file.replace(DIAGNOSTIC_REPORTS_FILE)



def build_full_diagnosis_prefill(user_id: str) -> dict[str, str]:
    """Build a text summary from saved medical history for Full Diagnosis prefill."""
    try:
        history = load_medical_history(user_id)
    except Exception:
        return {"summary": "", "notes": ""}
    if not isinstance(history, dict):
        return {"summary": "", "notes": ""}

    def val(key):
        return clean_text(history.get(key))

    summary_parts = []
    for label, key in [
        ("Conditions", "conditions"),
        ("Past medical events", "past_events"),
        ("Current medications", "current_medications"),
        ("Past medications", "past_medications"),
        ("Allergies", "allergies"),
        ("Family history", "family_history"),
        ("Smoking", "smoking"),
        ("Alcohol use", "alcohol_use"),
        ("Exercise level", "exercise_level"),
        ("Diet", "diet"),
        ("Sleep pattern", "sleep_pattern"),
        ("Vaccination history", "vaccination_history"),
        ("Pregnancy history", "pregnancy_history"),
        ("Blood transfusion history", "blood_transfusion_history"),
        ("Mental health history", "mental_health_history"),
        ("Implanted device", "implanted_device"),
        ("Other information", "other_information"),
    ]:
        v = val(key)
        if v and v.casefold() not in {"never smoked", "not specified"}:
            summary_parts.append(f"{label}: {v}")

    notes_parts = []
    for label, key in [
        ("Allergies", "allergies"),
        ("Current medications", "current_medications"),
        ("Past medical events", "past_events"),
        ("Family history", "family_history"),
    ]:
        v = val(key)
        if v:
            notes_parts.append(f"{label}: {v}")

    return {"summary": "\n".join(summary_parts).strip(), "notes": "\n".join(notes_parts).strip()}


def _apply_full_diagnosis_prefill(user_id: str, force: bool = False) -> None:
    """Prefill Full Diagnosis fields from saved medical history (no re-typing)."""
    prefill = build_full_diagnosis_prefill(user_id)
    summary = clean_text(prefill.get("summary"))
    notes = clean_text(prefill.get("notes"))
    if not summary and not notes:
        return
    # Simplified form keys
    if summary and (force or not clean_text(st.session_state.get("gd_clinical_case"))):
        st.session_state["gd_clinical_case"] = summary
    if notes and (force or not clean_text(st.session_state.get("gd_clinical_notes"))):
        st.session_state["gd_clinical_notes"] = notes
    # Embedded general_diagnostics dashboard keys
    if summary and (force or not clean_text(st.session_state.get("symptoms"))):
        st.session_state["symptoms"] = summary
        st.session_state["symptoms_input"] = summary
    if notes and (force or not clean_text(st.session_state.get("clinical_notes_input"))):
        st.session_state["clinical_notes_input"] = notes
    st.session_state["gd_prefill_user_id"] = clean_text(user_id)

def save_medical_history(user_id: str, history: dict) -> None:
    """Persist medical history until the same patient explicitly saves an edit."""
    patient_key = clean_text(user_id)
    if not patient_key:
        raise ValueError("A valid signed-in user ID is required.")

    clean_history = {
        key: clean_text(value)
        for key, value in history.items()
    }
    clean_history["updated_at"] = datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")

    with MEDICAL_HISTORY_LOCK:
        records = _read_medical_history_records_unlocked()
        records[patient_key] = clean_history

        MEDICAL_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        temporary_file = MEDICAL_HISTORY_FILE.with_suffix(".json.tmp")
        temporary_file.write_text(
            json.dumps(records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary_file.replace(MEDICAL_HISTORY_FILE)




# ---------------------------------------------------------------------------
# Family & Life-Stage Health (saved locally per user, no background worker)
# ---------------------------------------------------------------------------

def _life_stage_defaults() -> dict:
    return {
        "profile_type": "Myself (Adult)",
        "womens_health": {"cycles": [], "pregnancy": {}, "postnatal": []},
        "child_health": {"profiles": []},
        "youth_health": {"checkins": []},
        "geriatric_care": {"conditions": "", "medications": "", "caregiver_name": "", "caregiver_contact": "", "logs": [], "functional": []},
        "updated_at": "",
    }


def _read_life_stage_records_unlocked() -> dict:
    LIFE_STAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not LIFE_STAGE_FILE.is_file():
        return {}
    try:
        records = json.loads(LIFE_STAGE_FILE.read_text(encoding="utf-8"))
        return records if isinstance(records, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def load_life_stage_data(user_id: str) -> dict:
    data = _life_stage_defaults()
    patient_key = clean_text(user_id)
    if not patient_key:
        return data
    with LIFE_STAGE_LOCK:
        records = _read_life_stage_records_unlocked()
        saved = records.get(patient_key, {})
    if isinstance(saved, dict):
        for k in data:
            if k in saved and saved[k] is not None:
                data[k] = saved[k]
    # ensure nested shapes
    data.setdefault("womens_health", {}).setdefault("cycles", [])
    data["womens_health"].setdefault("pregnancy", {})
    data["womens_health"].setdefault("postnatal", [])
    data.setdefault("child_health", {}).setdefault("profiles", [])
    data.setdefault("youth_health", {}).setdefault("checkins", [])
    data.setdefault("geriatric_care", {}).setdefault("logs", [])
    data["geriatric_care"].setdefault("functional", [])
    return data


def save_life_stage_data(user_id: str, data: dict) -> None:
    patient_key = clean_text(user_id)
    if not patient_key:
        raise ValueError("A valid signed-in user ID is required.")
    payload = dict(data or {})
    payload["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with LIFE_STAGE_LOCK:
        records = _read_life_stage_records_unlocked()
        records[patient_key] = payload
        LIFE_STAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = LIFE_STAGE_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(LIFE_STAGE_FILE)


def _ls_age_days(dob_str: str):
    try:
        dob = datetime.strptime(clean_text(dob_str), "%Y-%m-%d").date()
    except Exception:
        return None
    return (datetime.now().date() - dob).days


def _ls_child_age_label(dob_str: str) -> str:
    days = _ls_age_days(dob_str)
    if days is None:
        return "DOB not set"
    if days < 0:
        return "DOB is in future"
    months = days // 30
    years = days // 365
    if years >= 2:
        return f"{years}y { (days % 365)//30 }m"
    if months >= 1:
        return f"{months} months ({days} days)"
    return f"{days} days"


def _pakistan_epi_schedule():
    # Reference: Pakistan EPI (common schedule). Keep editable/confirmable by clinic.
    return [
        {"vaccine": "BCG", "due_days": 0, "note": "At birth (as soon as possible)"},
        {"vaccine": "OPV-0", "due_days": 0, "note": "At birth"},
        {"vaccine": "Hepatitis B (Birth dose)", "due_days": 0, "note": "At birth"},
        {"vaccine": "OPV-1 + Pentavalent-1 + PCV-1 + Rotavirus-1", "due_days": 42, "note": "6 weeks"},
        {"vaccine": "OPV-2 + Pentavalent-2 + PCV-2 + Rotavirus-2", "due_days": 70, "note": "10 weeks"},
        {"vaccine": "OPV-3 + Pentavalent-3 + PCV-3", "due_days": 98, "note": "14 weeks"},
        {"vaccine": "IPV", "due_days": 98, "note": "14 weeks"},
        {"vaccine": "Measles-1 (MR-1)", "due_days": 270, "note": "9 months"},
        {"vaccine": "Typhoid Conjugate Vaccine (TCV)", "due_days": 270, "note": "9 months"},
        {"vaccine": "Measles-2 (MR-2)", "due_days": 450, "note": "15 months"},
    ]


def _life_stage_next_items(data: dict) -> list[str]:
    items = []
    # Women
    cycles = ((data.get("womens_health") or {}).get("cycles") or [])
    if cycles:
        last = cycles[-1]
        try:
            last_start = datetime.strptime(clean_text(last.get("start_date")), "%Y-%m-%d").date()
            cycle_len = int(float(last.get("cycle_length_days") or 28))
            nxt = last_start + timedelta(days=max(20, min(45, cycle_len)))
            items.append(f"Women’s health: next period estimate {nxt.isoformat()}.")
        except Exception:
            pass
    preg = ((data.get("womens_health") or {}).get("pregnancy") or {})
    edd = clean_text(preg.get("edd"))
    if edd:
        items.append(f"Pregnancy: expected delivery date (EDD) {edd}.")
    # Child vaccines
    for child in ((data.get("child_health") or {}).get("profiles") or []):
        dob = clean_text(child.get("dob"))
        days = _ls_age_days(dob)
        if days is None:
            continue
        given = {clean_text(v.get("vaccine")).lower() for v in (child.get("vaccines") or []) if clean_text(v.get("date_given"))}
        for row in _pakistan_epi_schedule():
            if row["vaccine"].lower() in given:
                continue
            if days >= row["due_days"] - 7:
                due_on = (datetime.strptime(dob, "%Y-%m-%d").date() + timedelta(days=row["due_days"])).isoformat()
                items.append(f"Child ({clean_text(child.get('name')) or 'Child'}): {row['vaccine']} due around {due_on}.")
                break
    # Youth
    checkins = ((data.get("youth_health") or {}).get("checkins") or [])
    if checkins:
        try:
            last_d = datetime.strptime(clean_text(checkins[-1].get("date")), "%Y-%m-%d").date()
            if (datetime.now().date() - last_d).days >= 7:
                items.append("Youth well-being: weekly check-in is due.")
        except Exception:
            pass
    # Geriatric
    logs = ((data.get("geriatric_care") or {}).get("logs") or [])
    if logs:
        last = logs[-1]
        try:
            sys = float(last.get("bp_sys") or 0); dia = float(last.get("bp_dia") or 0)
            sugar = float(last.get("blood_sugar") or 0)
            if (sys >= 140 or dia >= 90) or sugar >= 180:
                items.append("Geriatric care: last reading looks high — consider doctor follow-up.")
        except Exception:
            pass
    meds = clean_text((data.get("geriatric_care") or {}).get("medications"))
    if meds:
        items.append("Geriatric care: review today’s medication schedule.")
    return items[:6]
def life_stage_health_tab(user_id: str) -> None:
    """Family & life-stage health tracking (MVP): women, child, youth, geriatric."""
    data = load_life_stage_data(user_id)
    st.markdown(
        """
        <div class="hero-box">
            <h1>Family & Life-Stage Health</h1>
            <p>Track women’s health, child growth and vaccines, youth well-being, and geriatric care in one place.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("This is a tracking and support tool, not a diagnosis. For urgent symptoms, contact a doctor or emergency service.")

    due = _life_stage_next_items(data)
    if due:
        st.subheader("What needs attention")
        for item in due:
            st.info(item)

    profile_options = ["Myself (Adult)", "Women’s Health", "Child Health", "Youth / Student Health", "Geriatric Care"]
    current = clean_text(data.get("profile_type")) or "Myself (Adult)"
    if current not in profile_options:
        current = "Myself (Adult)"
    selected_profile = st.selectbox("I want to manage", profile_options, index=profile_options.index(current), key="ls_profile_type")
    if selected_profile != data.get("profile_type"):
        data["profile_type"] = selected_profile
        save_life_stage_data(user_id, data)

    # ------------------------- WOMEN'S HEALTH -------------------------
    if selected_profile == "Women’s Health":
        st.subheader("Women’s health")
        wh = data.setdefault("womens_health", {"cycles": [], "pregnancy": {}, "postnatal": []})
        wh.setdefault("cycles", []); wh.setdefault("pregnancy", {}); wh.setdefault("postnatal", [])

        with st.expander("Menstrual cycle tracking", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                period_start = st.date_input("Period start date", value=datetime.now().date(), key="wh_period_start")
            with c2:
                period_end = st.date_input("Period end date (optional)", value=datetime.now().date(), key="wh_period_end")
            with c3:
                cycle_len = st.number_input("Usual cycle length (days)", min_value=20, max_value=45, value=28, step=1, key="wh_cycle_len")
            symptoms = st.multiselect("Symptoms", ["Cramps", "Headache", "Mood changes", "Bloating", "Fatigue", "Heavy flow", "Spotting", "Back pain", "Other"], key="wh_symptoms")
            notes = st.text_area("Notes", key="wh_notes", height=80, placeholder="Flow, pain level, medicines, or anything to remember")
            if st.button("Save period entry", key="wh_save_cycle", use_container_width=True):
                wh["cycles"].append({
                    "start_date": period_start.isoformat(),
                    "end_date": period_end.isoformat() if period_end >= period_start else "",
                    "cycle_length_days": int(cycle_len),
                    "symptoms": symptoms,
                    "notes": clean_text(notes),
                    "saved_at": datetime.now().isoformat(timespec="minutes"),
                })
                data["womens_health"] = wh
                save_life_stage_data(user_id, data)
                st.success("Period entry saved.")
                st.rerun()
            if wh["cycles"]:
                last = wh["cycles"][-1]
                try:
                    last_start = datetime.strptime(clean_text(last.get("start_date")), "%Y-%m-%d").date()
                    est = last_start + timedelta(days=int(last.get("cycle_length_days") or 28))
                    st.info(f"Next period estimate: **{est.isoformat()}** (estimate only).")
                except Exception:
                    pass
                st.dataframe([{ "Start": c.get("start_date",""), "End": c.get("end_date",""), "Cycle days": c.get("cycle_length_days",""), "Symptoms": ", ".join(c.get("symptoms") or []), "Notes": c.get("notes","") } for c in reversed(wh["cycles"][-8:])], use_container_width=True, hide_index=True)

        with st.expander("Pregnancy / antenatal care"):
            preg = wh.setdefault("pregnancy", {})
            p1, p2 = st.columns(2)
            with p1:
                lmp_val = clean_text(preg.get("lmp"))
                try:
                    lmp_default = datetime.strptime(lmp_val, "%Y-%m-%d").date() if lmp_val else datetime.now().date()
                except Exception:
                    lmp_default = datetime.now().date()
                lmp = st.date_input("Last menstrual period (LMP)", value=lmp_default, key="wh_lmp")
            with p2:
                edd_calc = lmp + timedelta(days=280)
                edd = st.date_input("Expected delivery date (EDD)", value=edd_calc, key="wh_edd")
            visit_notes = st.text_area("Antenatal visit / plan notes", value=clean_text(preg.get("visit_notes")), key="wh_preg_notes", height=90, placeholder="Next visit date, doctor advice, tests, supplements...")
            checklist = ["Antenatal booking visit", "Blood pressure checked", "Blood tests / screening", "Ultrasound scan", "Iron/folic acid as advised", "Birth plan discussed"]
            done = preg.get("checklist") or []
            new_done = []
            st.markdown("**Antenatal checklist**")
            for item in checklist:
                if st.checkbox(item, value=item in done, key=f"wh_chk_{item}"):
                    new_done.append(item)
            if st.button("Save pregnancy details", key="wh_save_preg", use_container_width=True):
                preg.update({"lmp": lmp.isoformat(), "edd": edd.isoformat(), "visit_notes": clean_text(visit_notes), "checklist": new_done})
                wh["pregnancy"] = preg
                data["womens_health"] = wh
                save_life_stage_data(user_id, data)
                st.success("Pregnancy details saved.")

        with st.expander("Postnatal care"):
            pn1, pn2 = st.columns(2)
            with pn1:
                pn_date = st.date_input("Check-in date", value=datetime.now().date(), key="wh_pn_date")
                mood = st.selectbox("Mood / well-being", ["Feeling okay", "Tired", "Anxious", "Low mood", "Need support", "Prefer not to say"], key="wh_pn_mood")
            with pn2:
                feeding = st.selectbox("Feeding", ["Breastfeeding", "Formula", "Mixed", "Not applicable"], key="wh_pn_feed")
                bleeding = st.selectbox("Bleeding/recovery concern", ["Normal / improving", "Heavy or concerning", "Pain/fever", "Other concern", "None"], key="wh_pn_bleed")
            pn_notes = st.text_area("Postnatal notes", key="wh_pn_notes", height=80, placeholder="Sleep, pain, feeding issues, questions for doctor...")
            if st.button("Save postnatal check-in", key="wh_save_pn", use_container_width=True):
                wh.setdefault("postnatal", []).append({"date": pn_date.isoformat(), "mood": mood, "feeding": feeding, "bleeding": bleeding, "notes": clean_text(pn_notes)})
                data["womens_health"] = wh
                save_life_stage_data(user_id, data)
                st.success("Postnatal check-in saved.")
                st.rerun()
            if wh.get("postnatal"):
                st.dataframe(list(reversed(wh["postnatal"][-8:])), use_container_width=True, hide_index=True)

    # ------------------------- CHILD HEALTH -------------------------
    elif selected_profile == "Child Health":
        st.subheader("Child health")
        ch = data.setdefault("child_health", {"profiles": []})
        ch.setdefault("profiles", [])
        profiles = ch["profiles"]

        with st.expander("Add child profile", expanded=not profiles):
            n1, n2, n3 = st.columns(3)
            with n1:
                child_name = st.text_input("Child name", key="ch_name")
            with n2:
                child_dob = st.date_input("Date of birth", value=datetime.now().date(), min_value=datetime(2000,1,1).date(), max_value=datetime.now().date(), key="ch_dob")
            with n3:
                child_sex = st.selectbox("Sex", ["Male", "Female", "Other"], key="ch_sex")
            if st.button("Add child", key="ch_add", use_container_width=True):
                if not clean_text(child_name):
                    st.warning("Enter the child name.")
                else:
                    profiles.append({"id": f"CH-{len(profiles)+1}-{int(datetime.now().timestamp())}", "name": clean_text(child_name), "dob": child_dob.isoformat(), "sex": child_sex, "growth": [], "vaccines": [], "milestones": {}})
                    ch["profiles"] = profiles
                    data["child_health"] = ch
                    save_life_stage_data(user_id, data)
                    st.success("Child profile added.")
                    st.rerun()

        if not profiles:
            st.info("Add a child profile to start tracking growth, milestones, and vaccines.")
        else:
            names = [f"{p.get('name','Child')} ({_ls_child_age_label(p.get('dob',''))})" for p in profiles]
            idx = st.selectbox("Select child", list(range(len(names))), format_func=lambda i: names[i], key="ch_select")
            child = profiles[idx]
            st.caption(f"Age: **{_ls_child_age_label(child.get('dob',''))}**")

            with st.expander("Growth monitoring", expanded=True):
                g1,g2,g3,g4 = st.columns(4)
                with g1: g_date = st.date_input("Date", value=datetime.now().date(), key="ch_g_date")
                with g2: g_w = st.number_input("Weight (kg)", min_value=0.0, max_value=150.0, value=0.0, step=0.1, key="ch_g_w")
                with g3: g_h = st.number_input("Height (cm)", min_value=0.0, max_value=220.0, value=0.0, step=0.1, key="ch_g_h")
                with g4: g_hc = st.number_input("Head circ. (cm)", min_value=0.0, max_value=80.0, value=0.0, step=0.1, key="ch_g_hc")
                g_note = st.text_input("Note", key="ch_g_note", placeholder="Optional note")
                if st.button("Save growth entry", key="ch_save_growth", use_container_width=True):
                    child.setdefault("growth", []).append({"date": g_date.isoformat(), "weight_kg": g_w, "height_cm": g_h, "head_cm": g_hc, "note": clean_text(g_note)})
                    profiles[idx] = child; ch["profiles"]=profiles; data["child_health"]=ch; save_life_stage_data(user_id,data)
                    st.success("Growth entry saved.")
                    st.rerun()
                if child.get("growth"):
                    st.dataframe(list(reversed(child["growth"][-10:])), use_container_width=True, hide_index=True)

            with st.expander("Vaccination schedule (Pakistan EPI reference)"):
                st.caption("Dates are calculated from DOB. Confirm schedule with your clinic/doctor.")
                dob = clean_text(child.get("dob"))
                age_days = _ls_age_days(dob)
                given = {clean_text(v.get("vaccine")).lower(): v for v in (child.get("vaccines") or [])}
                for row in _pakistan_epi_schedule():
                    due_on = ""
                    if dob:
                        try:
                            due_on = (datetime.strptime(dob, "%Y-%m-%d").date() + timedelta(days=row["due_days"])).isoformat()
                        except Exception:
                            due_on = ""
                    was = given.get(row["vaccine"].lower(), {})
                    cA,cB,cC = st.columns([3,2,2])
                    cA.markdown(f"**{row['vaccine']}**  \n{row['note']} — due: {due_on or 'N/A'}")
                    given_date = cB.text_input("Date given", value=clean_text(was.get("date_given")), key=f"vac_{idx}_{row['vaccine']}", placeholder="YYYY-MM-DD")
                    status = "Done" if clean_text(given_date) else ("Due" if (age_days is not None and due_on and datetime.now().date().isoformat() >= due_on) else "Upcoming")
                    cC.write(status)
                if st.button("Save vaccination dates", key="ch_save_vac", use_container_width=True):
                    new_vacs = []
                    for row in _pakistan_epi_schedule():
                        val = clean_text(st.session_state.get(f"vac_{idx}_{row['vaccine']}"))
                        if val:
                            new_vacs.append({"vaccine": row["vaccine"], "date_given": val})
                    child["vaccines"] = new_vacs
                    profiles[idx]=child; ch["profiles"]=profiles; data["child_health"]=ch; save_life_stage_data(user_id,data)
                    st.success("Vaccination record saved.")
                    st.rerun()

            with st.expander("Development milestones (quick check)"):
                milestones = child.get("milestones") or {}
                items = [
                    "Smiles/responds (by 2-3 months)", "Holds head steady (by 4 months)", "Sits with support (by 6 months)",
                    "Crawls/stands with support (by 9-12 months)", "Walks (by 12-18 months)", "Says simple words (by 12-18 months)",
                    "Runs/climbs (by 2-3 years)", "Speaks short sentences (by 3 years)"
                ]
                new_ms = {}
                for m in items:
                    new_ms[m] = st.checkbox(m, value=bool(milestones.get(m)), key=f"ms_{idx}_{m}")
                ms_note = st.text_area("Milestone notes / concerns", value=clean_text(child.get("milestone_notes")), key=f"ms_note_{idx}", height=80)
                if st.button("Save milestones", key="ch_save_ms", use_container_width=True):
                    child["milestones"] = new_ms
                    child["milestone_notes"] = clean_text(ms_note)
                    profiles[idx]=child; ch["profiles"]=profiles; data["child_health"]=ch; save_life_stage_data(user_id,data)
                    st.success("Milestones saved.")

    # ------------------------- YOUTH / STUDENT HEALTH -------------------------
    elif selected_profile == "Youth / Student Health":
        st.subheader("Youth & student well-being")
        yh = data.setdefault("youth_health", {"checkins": []})
        yh.setdefault("checkins", [])
        st.caption("A simple self check-in for stress, sleep, nutrition and activity. Not a mental-health diagnosis.")

        y1,y2,y3 = st.columns(3)
        with y1:
            y_date = st.date_input("Date", value=datetime.now().date(), key="yh_date")
            sleep_hours = st.number_input("Sleep (hours)", min_value=0.0, max_value=24.0, value=7.0, step=0.5, key="yh_sleep")
        with y2:
            stress = st.slider("Stress level (1 = low, 10 = high)", 1, 10, 5, key="yh_stress")
            mood = st.selectbox("Mood", ["Good", "Okay", "Low", "Anxious", "Overwhelmed", "Prefer not to say"], key="yh_mood")
        with y3:
            activity = st.selectbox("Physical activity today", ["None", "15-30 min", "30-60 min", "60+ min"], key="yh_activity")
            screen = st.selectbox("Screen time", ["<2 hours", "2-4 hours", "4-8 hours", "8+ hours"], key="yh_screen")
        nutrition = st.text_area("Nutrition / hydration / notes", key="yh_notes", height=80, placeholder="Meals, water, caffeine, concerns...")
        if st.button("Save well-being check-in", key="yh_save", use_container_width=True):
            yh["checkins"].append({"date": y_date.isoformat(), "sleep_hours": sleep_hours, "stress": stress, "mood": mood, "activity": activity, "screen_time": screen, "notes": clean_text(nutrition)})
            data["youth_health"] = yh
            save_life_stage_data(user_id, data)
            st.success("Check-in saved.")
            st.rerun()
        if yh["checkins"]:
            st.dataframe(list(reversed(yh["checkins"][-10:])), use_container_width=True, hide_index=True)
            last = yh["checkins"][-1]
            if int(last.get("stress",0)) >= 8 or last.get("mood") in {"Anxious","Overwhelmed","Low"}:
                st.warning("You reported high stress/low mood. Consider talking to a trusted person or booking a doctor/counselor.")

    # ------------------------- GERIATRIC CARE -------------------------
    elif selected_profile == "Geriatric Care":
        st.subheader("Geriatric care")
        gc = data.setdefault("geriatric_care", {"conditions": "", "medications": "", "caregiver_name": "", "caregiver_contact": "", "logs": [], "functional": []})
        gc.setdefault("logs", []); gc.setdefault("functional", [])

        with st.expander("Care plan & caregiver", expanded=True):
            g1,g2 = st.columns(2)
            with g1:
                gc["conditions"] = st.text_area("Chronic conditions", value=clean_text(gc.get("conditions")), key="gc_conditions", height=90, placeholder="Diabetes, hypertension, arthritis...")
                gc["medications"] = st.text_area("Medications / schedule", value=clean_text(gc.get("medications")), key="gc_meds", height=90, placeholder="Name, dose, time (morning/evening)")
            with g2:
                gc["caregiver_name"] = st.text_input("Caregiver name", value=clean_text(gc.get("caregiver_name")), key="gc_cg_name")
                gc["caregiver_contact"] = st.text_input("Caregiver contact", value=clean_text(gc.get("caregiver_contact")), key="gc_cg_contact")
                st.info("Tip: keep medicine times and caregiver contact easy to find for emergencies.")
            if st.button("Save care plan", key="gc_save_plan", use_container_width=True):
                data["geriatric_care"] = gc
                save_life_stage_data(user_id, data)
                st.success("Care plan saved.")

        with st.expander("Daily health log (BP / sugar / meds)"):
            d1,d2,d3,d4 = st.columns(4)
            with d1:
                log_date = st.date_input("Date", value=datetime.now().date(), key="gc_log_date")
                bp_sys = st.number_input("BP systolic", min_value=0, max_value=260, value=120, key="gc_sys")
            with d2:
                bp_dia = st.number_input("BP diastolic", min_value=0, max_value=160, value=80, key="gc_dia")
                sugar = st.number_input("Blood sugar", min_value=0.0, max_value=600.0, value=0.0, step=1.0, key="gc_sugar")
            with d3:
                weight = st.number_input("Weight (kg)", min_value=0.0, max_value=300.0, value=0.0, step=0.1, key="gc_wt")
                meds_taken = st.selectbox("Medicines taken today?", ["Yes", "No", "Partially"], key="gc_meds_taken")
            with d4:
                fall = st.selectbox("Fall / mobility issue today?", ["No", "Yes - minor", "Yes - needs attention"], key="gc_fall")
                symptoms = st.text_input("Symptoms / notes", key="gc_symptoms", placeholder="Dizziness, pain, sleep...")
            if st.button("Save daily log", key="gc_save_log", use_container_width=True):
                gc.setdefault("logs", []).append({"date": log_date.isoformat(), "bp_sys": bp_sys, "bp_dia": bp_dia, "blood_sugar": sugar, "weight_kg": weight, "meds_taken": meds_taken, "fall": fall, "notes": clean_text(symptoms)})
                data["geriatric_care"] = gc
                save_life_stage_data(user_id, data)
                st.success("Daily log saved.")
                st.rerun()
            if gc.get("logs"):
                st.dataframe(list(reversed(gc["logs"][-14:])), use_container_width=True, hide_index=True)

        with st.expander("Functional health check (basic)"):
            st.caption("Simple daily-living check. If answers worsen, discuss with a doctor/caregiver.")
            qs = [
                "Can bathe/shower independently?",
                "Can dress independently?",
                "Can walk/move around safely?",
                "Can take medicines correctly?",
                "Can manage meals/eating?",
                "Can use phone/call for help?",
            ]
            answers = {}
            for q in qs:
                answers[q] = st.selectbox(q, ["Yes", "Needs some help", "Needs full help"], key=f"gc_fn_{q}")
            fn_note = st.text_area("Functional notes", key="gc_fn_note", height=70)
            if st.button("Save functional check", key="gc_save_fn", use_container_width=True):
                gc.setdefault("functional", []).append({"date": datetime.now().date().isoformat(), "answers": answers, "notes": clean_text(fn_note)})
                data["geriatric_care"] = gc
                save_life_stage_data(user_id, data)
                st.success("Functional check saved.")
                st.rerun()
            if gc.get("functional"):
                last_fn = gc["functional"][-1]
                st.write("Last check:", last_fn.get("date",""))

    else:
        st.info("Select a life-stage area above to start tracking.")

    st.markdown("---")
    st.caption("Reminder: this section stores your self-reported tracking information. Share important changes with your doctor.")


def medical_history_tab(user_id: str) -> None:
    """Render the editable patient medical-history interface."""
    history = load_medical_history(user_id)

    st.markdown(
        """
        <div class="hero-box">
            <h1>🩺 Patient Medical History</h1>
            <p>Maintain conditions, medications, allergies, family history and lifestyle information.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if history.get("updated_at"):
        st.caption(f"Last updated: {history['updated_at']}")

    allergy_options = load_allergy_reference_options()
    selected_allergies_default, other_allergy_default = _parse_saved_allergies(
        history.get("allergies", ""), allergy_options
    )
    selected_allergies_default = [a for a in selected_allergies_default if a in allergy_options]

    with st.form("medical_history_form", border=True, clear_on_submit=False):
        st.subheader("Medical History")
        left, right = st.columns(2, gap="large")
        with left:
            conditions = st.text_area(
                "Medical Conditions",
                value=history["conditions"],
                height=140,
                placeholder="One condition per line, e.g. Diabetes; Type 2 (Diagnosed 2018)",
            )
            current_medications = st.text_area(
                "Current Medications",
                value=history["current_medications"],
                height=140,
                placeholder="Medicine | Dose | Frequency",
            )
        with right:
            past_events = st.text_area(
                "Past Medical Events",
                value=history["past_events"],
                height=140,
                placeholder="Event | Details | Date",
            )
            selected_allergies = st.multiselect(
                "Allergies (select from list)",
                options=allergy_options,
                default=selected_allergies_default,
                help="Select allergies from the list. You can also add any allergy not listed below.",
                placeholder="Select allergies",
            )
            other_allergy_text = st.text_input(
                "Other allergy (if not in list)",
                value=other_allergy_default,
                placeholder="Type any other allergy, separated by commas",
            )
            allergies = _merge_allergy_values(selected_allergies, other_allergy_text)
            if allergies:
                st.caption("Saved allergies: " + allergies)

        second_left, second_right = st.columns(2, gap="large")
        with second_left:
            past_medications = st.text_area(
                "Past Medications",
                value=history["past_medications"],
                height=110,
            )
            family_history = st.text_area(
                "Family History",
                value=history["family_history"],
                height=140,
                placeholder="Condition | Relation | Notes",
            )
        with second_right:
            st.subheader("Lifestyle History")
            smoking = st.selectbox(
                "Smoking",
                ["Never smoked", "Former smoker", "Current smoker", "Prefer not to say"],
                index=["Never smoked", "Former smoker", "Current smoker", "Prefer not to say"].index(history["smoking"])
                if history["smoking"] in ["Never smoked", "Former smoker", "Current smoker", "Prefer not to say"] else 0,
            )
            alcohol_use = st.text_input("Alcohol Use", value=history["alcohol_use"])
            exercise_level = st.selectbox(
                "Exercise Level",
                ["Low", "Moderate", "High"],
                index=["Low", "Moderate", "High"].index(history["exercise_level"])
                if history["exercise_level"] in ["Low", "Moderate", "High"] else 0,
            )
            diet = st.text_input("Diet", value=history["diet"])
            sleep_pattern = st.text_input("Sleep Pattern", value=history["sleep_pattern"])

        st.subheader("Other Useful Information")
        c1, c2, c3 = st.columns(3)
        with c1:
            vaccination_history = st.text_area(
                "Vaccination History", value=history["vaccination_history"], height=100
            )
            pregnancy_history = st.text_area(
                "Pregnancy History", value=history["pregnancy_history"], height=100
            )
        with c2:
            blood_transfusion_history = st.text_area(
                "Blood Transfusion History",
                value=history["blood_transfusion_history"],
                height=100,
            )
            mental_health_history = st.text_area(
                "Mental Health History", value=history["mental_health_history"], height=100
            )
        with c3:
            implanted_device = st.text_area(
                "Implanted Medical Device", value=history["implanted_device"], height=100
            )
            other_information = st.text_area(
                "Other Information", value=history["other_information"], height=100
            )

        save_history = st.form_submit_button(
            "Save Medical History",
            type="primary",
            use_container_width=True,
        )

    if save_history:
        try:
            save_medical_history(
                user_id,
                {
                    "conditions": conditions,
                    "past_events": past_events,
                    "current_medications": current_medications,
                    "past_medications": past_medications,
                    "allergies": allergies,
                    "family_history": family_history,
                    "smoking": smoking,
                    "alcohol_use": alcohol_use,
                    "exercise_level": exercise_level,
                    "diet": diet,
                    "sleep_pattern": sleep_pattern,
                    "vaccination_history": vaccination_history,
                    "pregnancy_history": pregnancy_history,
                    "blood_transfusion_history": blood_transfusion_history,
                    "mental_health_history": mental_health_history,
                    "implanted_device": implanted_device,
                    "other_information": other_information,
                },
            )
            st.success("Medical history saved successfully.")
        except Exception as error:
            st.error("The medical history could not be saved.")
            with st.expander("Technical error"):
                st.code(str(error))

    st.markdown("---")
    st.subheader("Lab / Test Results")
    st.caption(
        "Select an exam and test from the list. The list contains exam/test names only (no results). "
        "The patient or attendant can enter the result manually."
    )

    lab_map = load_lab_test_reference_map()
    saved_lab_results = load_lab_test_results(user_id)

    if saved_lab_results:
        with st.expander("Saved test results", expanded=True):
            rows = []
            for exam_name, tests in saved_lab_results.items():
                for test_name, payload in tests.items():
                    rows.append({
                        "Exam": exam_name,
                        "Test": test_name,
                        "Result (manual)": clean_text((payload or {}).get("value")),
                        "Updated": clean_text((payload or {}).get("updated_at")),
                    })
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    exam_options = [""] + sorted(lab_map.keys())
    selected_exam = st.selectbox(
        "Exam / Panel",
        options=exam_options,
        key="mh_lab_exam",
        help="Choose the exam/panel from the provided list.",
    )
    test_options = lab_map.get(selected_exam, []) if selected_exam else []
    selected_tests = st.multiselect(
        "Tests",
        options=test_options,
        key="mh_lab_tests",
        help="Choose one or more tests. Then enter the result manually below.",
        placeholder="Select test(s)",
    )

    if selected_exam and selected_tests:
        st.markdown("**Enter result manually (patient/attendant):**")
        new_values: dict[str, str] = {}
        for tname in selected_tests:
            existing = ((saved_lab_results.get(selected_exam) or {}).get(tname) or {}).get("value", "")
            new_values[tname] = st.text_input(
                f"Result for {tname}",
                value=clean_text(existing),
                key=f"mh_lab_val__{selected_exam}__{tname}",
                placeholder="Enter result manually (e.g. 13.5, Positive, Normal)",
            )

        c_save, c_clear = st.columns([2, 1])
        with c_save:
            if st.button("Save test results", key="mh_save_lab_results", type="primary", use_container_width=True):
                to_save = load_lab_test_results(user_id)
                exam_bucket = to_save.setdefault(selected_exam, {})
                saved_count = 0
                for tname, val in new_values.items():
                    v = clean_text(val)
                    if not v:
                        continue
                    exam_bucket[tname] = {
                        "value": v,
                        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    }
                    saved_count += 1
                if saved_count == 0:
                    st.warning("Enter at least one result before saving.")
                else:
                    try:
                        save_lab_test_results(user_id, to_save)
                        st.success(f"Saved {saved_count} test result(s).")
                        st.rerun()
                    except Exception as e:
                        st.error("Could not save test results.")
                        st.code(str(e))
        with c_clear:
            if st.button("Clear selected test results", key="mh_clear_lab_results", use_container_width=True):
                to_save = load_lab_test_results(user_id)
                exam_bucket = to_save.get(selected_exam, {})
                for tname in selected_tests:
                    exam_bucket.pop(tname, None)
                if exam_bucket:
                    to_save[selected_exam] = exam_bucket
                else:
                    to_save.pop(selected_exam, None)
                try:
                    save_lab_test_results(user_id, to_save)
                    st.success("Selected test results cleared.")
                    st.rerun()
                except Exception as e:
                    st.error("Could not clear test results.")
                    st.code(str(e))
    elif selected_exam:
        st.info("Select one or more tests to enter results.")




# ---------------------------------------------------------
# Breast Cancer Diagnosis integration
# ---------------------------------------------------------
BREAST_CANCER_MODEL_FILE = (
    BASE_DIR / "breast_cancer" / "model" / "breast_cancer_model.joblib"
)
BREAST_CANCER_CLASS_INDEX_FILE = (
    BASE_DIR / "breast_cancer" / "model" / "class_indices.json"
)
BREAST_CANCER_IMG_SIZE = (128, 128)


@st.cache_resource(show_spinner="Loading the Breast Cancer Diagnosis model...")
def load_breast_cancer_model():
    """Load and cache the supplied breast-ultrasound classifier."""
    import joblib

    if not BREAST_CANCER_MODEL_FILE.is_file():
        raise FileNotFoundError(
            f"Model file not found: {BREAST_CANCER_MODEL_FILE}"
        )
    if not BREAST_CANCER_CLASS_INDEX_FILE.is_file():
        raise FileNotFoundError(
            f"Class index file not found: {BREAST_CANCER_CLASS_INDEX_FILE}"
        )

    bundle = joblib.load(BREAST_CANCER_MODEL_FILE)
    with BREAST_CANCER_CLASS_INDEX_FILE.open("r", encoding="utf-8") as file:
        class_to_idx = json.load(file)
    idx_to_class = {int(value): str(key) for key, value in class_to_idx.items()}
    return bundle, idx_to_class


def extract_breast_cancer_features(pil_image):
    """Extract the HOG/LBP/intensity features expected by the supplied model."""
    import cv2
    import numpy as np
    from skimage.feature import hog, local_binary_pattern

    gray = np.array(pil_image.convert("L"))
    gray = cv2.resize(gray, BREAST_CANCER_IMG_SIZE)
    gray_eq = cv2.equalizeHist(gray)

    hog_feat = hog(
        gray_eq,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )

    lbp = local_binary_pattern(gray_eq, P=24, R=3, method="uniform")
    n_bins = int(lbp.max() + 1)
    lbp_hist, _ = np.histogram(
        lbp.ravel(),
        bins=n_bins,
        range=(0, n_bins),
        density=True,
    )

    gray_hist = cv2.calcHist([gray_eq], [0], None, [32], [0, 256]).flatten()
    gray_hist = gray_hist / (gray_hist.sum() + 1e-8)

    stats = np.array(
        [
            gray.mean(),
            gray.std(),
            np.median(gray),
            gray_eq.mean(),
            gray_eq.std(),
        ]
    )

    return np.concatenate([hog_feat, lbp_hist, gray_hist, stats]).astype(
        "float32"
    )


def predict_breast_cancer(bundle, idx_to_class, pil_image):
    """Classify an uploaded breast-ultrasound image."""
    features = extract_breast_cancer_features(pil_image).reshape(1, -1)
    features_scaled = bundle["scaler"].transform(features)
    probs = bundle["model"].predict_proba(features_scaled)[0]
    probabilities = {
        idx_to_class[index]: float(probs[index])
        for index in range(len(probs))
    }
    predicted_class = max(probabilities, key=probabilities.get)
    return predicted_class, probabilities


def make_breast_cancer_pdf(
    image_path,
    predicted_class,
    probabilities,
    patient_name,
    patient_age,
    notes,
):
    """Create the same downloadable PDF report as the standalone interface."""
    from fpdf import FPDF

    class BreastCancerReportPDF(FPDF):
        def header(self):
            self.set_fill_color(173, 20, 87)
            self.rect(0, 0, 210, 25, style="F")
            self.set_text_color(255, 255, 255)
            self.set_font("Helvetica", "B", 16)
            self.set_xy(10, 7)
            self.cell(
                0,
                10,
                "Breast Ultrasound Classification Report",
                new_x="LMARGIN",
                new_y="NEXT",
            )
            self.set_text_color(0, 0, 0)
            self.ln(15)

        def footer(self):
            self.set_y(-18)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(120, 120, 120)
            self.multi_cell(
                0,
                4,
                "Disclaimer: This report is generated by an AI/Machine Learning "
                "model for clinical decision support / research only. It is not "
                "a medical diagnosis. Consult a qualified radiologist or doctor.",
                align="C",
            )

    pdf = BreastCancerReportPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Scan Information", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(
        0,
        7,
        f"Patient Name : {patient_name or 'N/A'}",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.cell(
        0,
        7,
        f"Age          : {patient_age or 'N/A'}",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.cell(
        0,
        7,
        f"Report Date  : {datetime.now().strftime('%d-%m-%Y %H:%M')}",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(
        0,
        8,
        "Uploaded Ultrasound Image",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    try:
        pdf.image(image_path, x=65, w=80)
    except Exception:
        pass
    pdf.ln(6)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Prediction Result", new_x="LMARGIN", new_y="NEXT")

    colors = {
        "benign": (0, 140, 60),
        "malignant": (200, 30, 30),
        "normal": (30, 100, 200),
    }
    red, green, blue = colors.get(
        predicted_class.lower(),
        (0, 0, 0),
    )
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(red, green, blue)
    pdf.cell(
        0,
        10,
        f"Predicted Class: {predicted_class.upper()}",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(90, 8, "Class", border=1)
    pdf.cell(60, 8, "Probability", border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for class_name, probability in sorted(
        probabilities.items(),
        key=lambda item: -item[1],
    ):
        pdf.cell(90, 8, class_name.capitalize(), border=1)
        pdf.cell(
            60,
            8,
            f"{probability * 100:.2f}%",
            border=1,
            new_x="LMARGIN",
            new_y="NEXT",
        )

    if notes:
        pdf.ln(6)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 8, "Notes", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 6, notes)

    output = pdf.output()
    return bytes(output) if not isinstance(output, bytes) else output


def breast_cancer_diagnosis_page():
    """Integrated version of the supplied standalone breast-cancer interface."""
    import tempfile
    from PIL import Image

    identity = logged_in_patient_identity()
    allowed, message, subscription = service_access_allowed(str(identity["user_id"]), "breast_cancer")
    if not allowed:
        top_navigation("Breast Cancer Diagnosis")
        if st.button("Back to Dashboard", key="bc_back_blocked", type="tertiary"):
            st.session_state.active_page = "dashboard"
            st.rerun()
        render_payment_gate("breast_cancer", identity, subscription)
        st.stop()

    st.markdown(
        """
        <style>
            [data-testid="stSidebar"] { display: none !important; }

            .stApp,
            [data-testid="stAppViewContainer"] {
                background: #FCE4EC !important;
            }

            .block-container {
                max-width: 1120px;
                padding-top: 2.2rem;
                padding-bottom: 3rem;
            }

            .hero-box {
                background: #FCE4EC;
                border: 1px solid rgba(173, 20, 87, 0.22);
                border-radius: 22px;
                padding: 28px 32px;
                margin-bottom: 18px;
                box-shadow: 0 12px 30px rgba(173, 20, 87, 0.12);
            }

            .hero-box h1 {
                color: #5d1636;
                margin: 0 0 8px 0;
                font-size: 2.25rem;
            }

            .hero-box p {
                color: #765267;
                font-size: 1.05rem;
                margin: 0;
            }

            div[data-testid="stExpander"],
            div[data-testid="stFileUploader"] {
                border-color: rgba(173, 20, 87, 0.20) !important;
            }

            .result-card {
                background: rgba(255,255,255,0.78);
                border: 1px solid rgba(173,20,87,0.16);
                border-radius: 18px;
                padding: 18px 22px;
                margin-top: 18px;
            }

            .small-note {
                color: #77596a;
                font-size: 0.92rem;
            }

            button[kind="primary"] {
                background: #ad1457 !important;
                border-color: #ad1457 !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if st.button("← Back to Dashboard", key="bc_back_to_dashboard"):
        st.session_state.active_page = "dashboard"
        st.rerun()

    st.markdown(
        """
        <div class="hero-box">
            <h1>🎀 Breast Cancer Diagnosis</h1>
            <p>Upload a breast ultrasound image for Benign / Malignant / Normal classification.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "Clinical decision support only. Do not use this model as a standalone "
        "diagnosis or as a substitute for a radiologist's or doctor's assessment."
    )

    try:
        model_bundle, idx_to_class = load_breast_cancer_model()
    except Exception as error:
        st.error("The Breast Cancer Diagnosis model could not be loaded.")
        st.code(str(error))
        return

    identity = logged_in_patient_identity()
    with st.expander(
        f"{identity['role']} / scan details (linked to the logged-in account)"
    ):
        st.caption(f"{identity['role']} identity is automatically linked to the currently logged-in account.")
        patient_name = st.text_input(
            identity["name_label"],
            value=str(identity["name"]),
            key="bc_patient_name",
            disabled=True,
        )
        patient_age = st.text_input(
            "Age",
            value=str(identity["age"]) if int(identity["age"]) > 0 else "",
            key="bc_patient_age",
            disabled=True,
        )
        notes = st.text_area(
            "Additional Notes",
            value="",
            key="bc_notes",
        )

    uploaded_file = st.file_uploader(
        "Upload a breast ultrasound image",
        type=["png", "jpg", "jpeg"],
        key="bc_ultrasound_uploader",
    )

    if uploaded_file is not None:
        try:
            current_bytes = uploaded_file.getvalue()
            pil_image = Image.open(uploaded_file).convert("RGB")
        except Exception:
            st.error("The uploaded file could not be read as an image.")
            return

        st.image(
            pil_image,
            caption="Uploaded Image",
            use_container_width=True,
        )

        if st.button(
            "🔍 Predict",
            type="primary",
            use_container_width=True,
            key="bc_predict",
        ):
            if current_user_is_doctor() and not current_user_is_admin():
                identity = logged_in_patient_identity()
                access_ok, access_msg, _ = service_access_allowed(str(identity["user_id"]), "breast_cancer")
                if not access_ok:
                    st.error(access_msg)
                    st.stop()
                record_service_usage(str(identity["user_id"]), "breast_cancer")
            with st.spinner("Model is analyzing the image..."):
                predicted_class, probabilities = predict_breast_cancer(
                    model_bundle,
                    idx_to_class,
                    pil_image,
                )

            st.session_state["bc_predicted_class"] = predicted_class
            st.session_state["bc_probabilities"] = probabilities
            st.session_state["bc_image_bytes"] = current_bytes
            st.session_state["bc_image_name"] = uploaded_file.name

    if "bc_predicted_class" in st.session_state:
        predicted_class = st.session_state["bc_predicted_class"]
        probabilities = st.session_state["bc_probabilities"]

        color = {
            "benign": "green",
            "malignant": "red",
            "normal": "blue",
        }.get(predicted_class.lower(), "gray")

        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.markdown(f"### Result: :{color}[{predicted_class.upper()}]")

        top_confidence = max(probabilities.values())
        if top_confidence < 0.50:
            st.info(
                "ℹ️ Confidence is quite low. This image may not be a breast "
                "ultrasound scan, or the scan quality/angle may be unusual for "
                "the model. Interpret this result with caution."
            )

        st.subheader("Class Probabilities")
        st.bar_chart(probabilities)
        for class_name, probability in sorted(
            probabilities.items(),
            key=lambda item: -item[1],
        ):
            st.write(
                f"**{class_name.capitalize()}**: "
                f"{probability * 100:.2f}%"
            )
            st.progress(float(probability))

        try:
            image_bytes = st.session_state.get("bc_image_bytes")
            if image_bytes:
                with tempfile.TemporaryDirectory() as temporary_dir:
                    suffix = (
                        Path(
                            st.session_state.get(
                                "bc_image_name",
                                "scan.png",
                            )
                        ).suffix
                        or ".png"
                    )
                    image_path = (
                        Path(temporary_dir) / f"uploaded_image{suffix}"
                    )
                    image_path.write_bytes(image_bytes)

                    pdf_bytes = make_breast_cancer_pdf(
                        str(image_path),
                        predicted_class,
                        probabilities,
                        patient_name,
                        patient_age,
                        notes,
                    )

                safe_name = re.sub(
                    r"[^A-Za-z0-9_-]+",
                    "_",
                    patient_name.strip() or "patient",
                )
                st.download_button(
                    "⬇️ Download PDF Report",
                    data=pdf_bytes,
                    file_name=(
                        f"breast_ultrasound_report_{safe_name}.pdf"
                    ),
                    mime="application/pdf",
                    use_container_width=True,
                    key="bc_download_pdf",
                )
        except Exception as error:
            st.warning(f"PDF generation is unavailable: {error}")

        st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("Fees & payments (Pricing plans)", expanded=False):
        render_pricing_plans("dashboard")


def render_signup_form(widget_prefix: str, auto_login: bool = False) -> None:
    """Render the shared account-creation form.

    ``widget_prefix`` keeps Streamlit widget keys unique when the form is shown
    more than once in the same script run (public login page + admin panel).
    With ``auto_login`` the new account is signed in immediately.
    """
    if clean_text(st.session_state.get(f"{widget_prefix}_user_type", "Patient")).casefold() == "patient":
        st.markdown(
            """
            <div style="border:1px solid #fde68a; border-radius:14px; padding:12px 14px;
                        background:#fffbeb; margin-bottom:10px; max-width:520px;">
                <div style="font-weight:800; color:#92400e; letter-spacing:.04em; font-size:0.85rem;
                            text-transform:uppercase;">Registration fee</div>
                <div style="font-size:1.6rem; font-weight:800; color:#0f172a; margin:4px 0;">Rs. 280<span style="font-size:0.9rem; font-weight:600; color:#64748b;">, one time only</span></div>
                <div style="font-size:0.82rem; color:#78350f;">
                    Each patient registers at Rs. 280. After registration, service unlock charges apply.
                    Admin confirms payment and activates the account. Transfer to Askari A/C 07250200024687;
                    Smart E-Health (SMC-PVT) LTD; then upload the receipt for confirmation
                    (or send it on WhatsApp) with the reference shown after sign-up.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # User type must be outside the form so changing it immediately reruns the
    # script and reveals the doctor-only PMDC fields below.
    signup_user_type = st.selectbox(
        "User type",
        USER_TYPE_OPTIONS,
        key=f"{widget_prefix}_user_type",
    )

    signup_other_user_type = ""
    if signup_user_type == "Others":
        signup_other_user_type = st.text_input(
            "Specify user type",
            placeholder="Enter your user type",
            key=f"{widget_prefix}_other_user_type",
        )

    with st.form(f"{widget_prefix}_form", clear_on_submit=False, border=True):
        full_name = st.text_input(
            "Full name",
            placeholder="Enter your full name",
            key=f"{widget_prefix}_full_name",
        )
        gender = st.selectbox(
            "Gender",
            ["Male", "Female", "Other", "Prefer not to say"],
            key=f"{widget_prefix}_gender",
        )
        email = st.text_input(
            "Email",
            placeholder="name@example.com",
            key=f"{widget_prefix}_email",
        )
        username = st.text_input(
            "Choose username",
            placeholder="Choose a username",
            key=f"{widget_prefix}_username",
        )
        doctor_pmdc = ""
        if clean_text(signup_user_type).casefold() == "doctor":
            doctor_pmdc = st.text_input(
                "PMDC No. *",
                placeholder="e.g. 12345",
                help="Doctors sign in through the normal login page using this PMDC No.",
                key=f"{widget_prefix}_pmdc",
            )
        new_password = st.text_input(
            "Choose password",
            type="password",
            placeholder="At least 6 characters",
            key=f"{widget_prefix}_password",
        )
        confirm_password = st.text_input(
            "Confirm password",
            type="password",
            placeholder="Write the password again",
            key=f"{widget_prefix}_confirm_password",
        )
        signup_submitted = st.form_submit_button(
            "Create account",
            use_container_width=True,
        )

    if signup_submitted:
        username_clean = normalize_username(username)

        if not all([
            full_name.strip(),
            gender.strip(),
            email.strip(),
            username_clean,
            new_password,
            confirm_password,
        ]):
            st.warning("Please complete every field.")
        elif signup_user_type == "Others" and not signup_other_user_type.strip():
            st.warning("Please specify your user type.")
        elif not valid_email(email):
            st.warning("Enter a valid email address.")
        elif not re.fullmatch(r"[a-z0-9_.-]{3,30}", username_clean):
            st.warning(
                "Username must be 3-30 characters and use only letters, numbers, _, . or -."
            )
        elif clean_text(signup_user_type).casefold() == "doctor" and not normalize_pmdc(doctor_pmdc):
            st.warning("PMDC No. is required for a doctor account.")
        elif (
            clean_text(signup_user_type).casefold() == "doctor"
            and find_user_by_pmdc(normalize_pmdc(doctor_pmdc))
        ):
            st.error("A doctor account already exists for this PMDC No.")
        elif len(new_password) < 6:
            st.warning("Password must contain at least 6 characters.")
        elif new_password != confirm_password:
            st.warning("The two passwords do not match.")
        else:
            try:
                user = create_user(
                    full_name,
                    email,
                    username_clean,
                    new_password,
                    signup_user_type,
                    gender,
                    signup_other_user_type,
                )
                if clean_text(signup_user_type).casefold() == "doctor":
                    update_user_fields(
                        user["user_id"],
                        {
                            "pmdc_no": normalize_pmdc(doctor_pmdc),
                            "clinic_id": DEFAULT_CLINIC_ID,
                        },
                    )
                if clean_text(signup_user_type).casefold() == "patient":
                    try:
                        upsert_service_subscription(
                            patient_id=user.get("user_id", ""),
                            patient_name=full_name,
                            service="registration",
                            status="pending",
                            amount="280",
                            payment_reference=f"SIGN-{user.get('user_id', '')}",
                            verified_by="admin-signup",
                        )
                    except Exception:
                        pass
                if auto_login:
                    save_login_session(user)
                    update_last_login(user["user_id"])
                    st.session_state.signup_user_id = user["user_id"]
                    st.session_state.active_page = "dashboard"
                    st.rerun()
                else:
                    new_id = str(user.get("user_id", ""))
                    wa_text = _wa_receipt_message(
                        new_id, "Patient Registration", 280, f"SIGN-{new_id}"
                    )
                    st.success(
                        f"Account created. Your unique User ID is **{new_id}**. "
                        f"Share this ID at the clinic or on WhatsApp when you send your Rs. 280 receipt."
                    )
                    if clean_text(signup_user_type).casefold() == "patient":
                        st.warning(
                            "Patient registration fee: **Rs. 280**; payable by bank transfer. "
                            "The account stays locked until the admin verifies the payment."
                        )
                        st.link_button(
                            "📲 Send receipt on WhatsApp for Rs. 280",
                            _wa_link(wa_text),
                            use_container_width=True,
                        )
                        render_receipt_uploader(
                            "registration",
                            "Patient Registration",
                            280,
                            f"SIGN-{new_id}",
                            known_patient_id=new_id,
                        )
            except ValueError as error:
                st.warning(str(error))
            except Exception as error:
                st.error("The account could not be saved to Google Sheets.")
                with st.expander("Technical error"):
                    st.code(str(error))


def _registration_request_state_key(prefix: str) -> str:
    """Keep the post-submit payment panel visible across Streamlit reruns."""
    return f"{prefix}_last_registration_request"


def _render_registration_payment_panel(info: dict[str, str], prefix: str) -> None:
    """Open the request-submitted popup."""
    _registration_payment_dialog(info, prefix)


@st.dialog("Request submitted", width="large")
def _registration_payment_dialog(info: dict[str, str], prefix: str) -> None:
    """Popup after signup: shows submitted request, payment, and receipt upload."""
    request_id = clean_text(info.get("request_id"))
    full_name = clean_text(info.get("full_name"))
    phone = clean_text(info.get("phone"))
    email = clean_text(info.get("email"))
    cnic = clean_text(info.get("cnic"))
    dob = clean_text(info.get("date_of_birth"))
    age = clean_text(info.get("age"))
    gender = clean_text(info.get("gender"))
    blood_group = clean_text(info.get("blood_group"))
    address = clean_text(info.get("address"))
    emergency_name = clean_text(info.get("emergency_name"))
    emergency_phone = clean_text(info.get("emergency_phone"))
    username = clean_text(info.get("username"))
    user_type = clean_text(info.get("user_type")) or "Patient"
    pmdc_no = clean_text(info.get("pmdc_no"))
    specialty = clean_text(info.get("specialty"))
    clinic_name = clean_text(info.get("clinic_name"))
    owner_name = clean_text(info.get("owner_name"))
    clinic_registration_no = clean_text(info.get("clinic_registration_no"))
    clinic_type = clean_text(info.get("clinic_type"))
    clinic_services = clean_text(info.get("clinic_services"))
    clinic_doctors_count = clean_text(info.get("clinic_doctors_count"))
    is_doctor = user_type.casefold() == "doctor"
    is_clinic = is_clinic_user_type(user_type)

    st.success(
        f"Your {('clinic' if is_clinic else 'doctor' if is_doctor else 'patient')} "
        "request has been submitted."
    )
    st.markdown(f"**Reference:** `{request_id}`")
    st.caption(
        "Save this reference. IHS uses it to find your request."
        if is_clinic
        else "Save this reference. The clinic uses it to find your request."
    )

    if is_clinic:
        st.info(
            f"**Request received.** Your reference is `{request_id}`. Save it; IHS needs it "
            "to verify your clinic details.\n\n"
            "**Next step:** IHS checks the clinic registration and owner CNIC, then confirms "
            "registration/payment (Rs. 14,000 for 100 patient slots; services unlock Rs. 28,000 after registration, usage limit to be confirmed) "
            "and creates your clinic login. Your Clinic ID (starts with **C-**), username and temporary password are sent on WhatsApp."
        )
        st.markdown(
            f"""
            <div style="border:1px solid #e2e8f0; border-radius:12px; padding:10px 12px;
                        background:#ffffff; font-size:0.8rem; color:#0f172a; line-height:1.6; margin-bottom:10px;">
              <b>Clinic:</b> {html.escape(clinic_name or '-')} &nbsp;|&nbsp; <b>Type:</b> {html.escape(clinic_type or '-')}<br/>
              <b>Owner:</b> {html.escape(owner_name or full_name or '-')} &nbsp;|&nbsp; <b>CNIC:</b> {html.escape(cnic or '-')}<br/>
              <b>Registration no.:</b> {html.escape(clinic_registration_no or '-')}<br/>
              <b>Services:</b> {html.escape(clinic_services or '-')}<br/>
              <b>Doctors:</b> {html.escape(clinic_doctors_count or '-')} &nbsp;|&nbsp;
              <b>WhatsApp / phone:</b> {html.escape(phone or '-')}<br/>
              <b>Email:</b> {html.escape(email or '-')} &nbsp;|&nbsp; <b>Address:</b> {html.escape(address or '-')}<br/>
              <b>Preferred username:</b> {html.escape(username or '-')}
            </div>
            """,
            unsafe_allow_html=True,
        )
        admin_message = (
            "Assalamualaikum, new clinic signup request on IHS:\n"
            f"Reference: {request_id}\n"
            f"Clinic: {clinic_name or '-'} ({clinic_type or '-'})\n"
            f"Owner: {owner_name or full_name or '-'}\n"
            f"Owner CNIC: {cnic or '-'}\n"
            f"Registration no.: {clinic_registration_no or '-'}\n"
            f"Services: {clinic_services or '-'}\n"
            f"Doctors: {clinic_doctors_count or '-'}\n"
            f"WhatsApp / phone: {phone or '-'}\n"
            f"Email: {email or '-'}\n"
            f"Address: {address or '-'}\n"
            f"Preferred username: {username or '-'}\n"
            "Please verify the clinic and create the clinic login."
        )
        st.link_button("Send my details to IHS on WhatsApp", _wa_link(admin_message), use_container_width=True)
        if st.button("Close", key=f"{prefix}_close_clinic_request", use_container_width=True):
            st.session_state[f"{prefix}_request_dialog_open"] = False
            st.rerun()
        return

    if is_doctor:
        if specialty:
            st.markdown(f"**Specialty:** {specialty}")
        st.info(
            f"**Request received.** Your reference is `{request_id}`. Save it; the clinic needs it to verify your PMDC No.\n\n"
            "**Next step:** the clinic verifies your PMDC registration and creates your doctor login. "
            "Doctor accounts are free. Your Doctor ID (starts with **D-**), username and temporary password "
            "are sent on WhatsApp."
        )
        admin_message = (
            "Assalamualaikum, new doctor registration request on IHS:\n"
            f"Reference: {request_id}\n"
            f"Name: {full_name or '-'}\n"
            f"PMDC No.: {pmdc_no or '-'}\n"
            f"Specialty: {specialty or '-'}\n"
            f"WhatsApp / phone: {phone or '-'}\n"
            f"Email: {email or '-'}\n"
            f"Preferred username: {username or '-'}\n"
            "Please verify PMDC and create the doctor account."
        )
        st.link_button("Send my details to the clinic on WhatsApp", _wa_link(admin_message), use_container_width=True)
        if st.button("Close", key=f"{prefix}_close_doctor_request", use_container_width=True):
            st.session_state[f"{prefix}_request_dialog_open"] = False
            st.rerun()
        return

    st.info(
        f"**Request received.** Your reference is `{request_id}`. Save it; the clinic needs it to verify your payment.\n\n"
        "**Next step:** pay the one-time Rs. 280 registration fee using the details below, then upload your receipt here. "
        "Your Patient ID, username and password are created after the clinic verifies the payment."
    )
    st.markdown(
        f"""
        <div style="border:1px solid #e2e8f0; border-radius:12px; padding:10px 12px;
                    background:#ffffff; font-size:0.8rem; color:#0f172a; line-height:1.6; margin-bottom:10px;">
          <b>Bank:</b> {BANK_DETAILS['bank']} &nbsp;|&nbsp; <b>A/C:</b> {BANK_DETAILS['account_number']}<br/>
          <b>Title:</b> {BANK_DETAILS['account_title']}<br/>
          <b>IBAN:</b> {BANK_DETAILS['iban']}<br/>
          <b>Amount:</b> Rs. 280
        </div>
        """,
        unsafe_allow_html=True,
    )
    admin_message = (
        "Assalamualaikum, new patient registration request on IHS:\n"
        f"Reference: {request_id}\n"
        f"Name: {full_name or '-'}\n"
        f"CNIC: {cnic or '-'}\n"
        f"WhatsApp / phone: {phone or '-'}\n"
        f"Email: {email or '-'}\n"
        f"Date of birth: {dob or '-'} (Age {age or '-'})\n"
        f"Gender: {gender or '-'}\n"
        f"Blood group: {blood_group or '-'}\n"
        f"Address: {address or '-'}\n"
        f"Emergency contact: {emergency_name or '-'} {emergency_phone}\n"
        f"Preferred username: {username or '-'}\n"
        "Rs. 280 registration fee; receipt attached/follows. Please verify and create the account."
    )
    st.link_button("Send my details to the clinic on WhatsApp", _wa_link(admin_message), use_container_width=True)
    st.markdown("#### Upload receipt of payment")
    st.caption("Attach the bank transfer receipt here (JPG, PNG, WEBP or PDF). The admin will see it while approving your request.")
    render_registration_receipt_uploader(request_id, full_name)
    if st.button("Close", key=f"{prefix}_close_request", use_container_width=True):
        st.session_state[f"{prefix}_request_dialog_open"] = False
        st.rerun()


def render_public_patient_registration(prefix: str = "public_patient") -> None:
    """Public signup for a patient, doctor or clinic request.

    No account is created here. The request is saved in the RegistrationRequests
    sheet and IHS creates the login after the right check: Rs. 280 payment for
    patients, PMDC for doctors, or clinic registration and owner CNIC.
    """
    state_key = _registration_request_state_key(prefix)
    dialog_open_key = f"{prefix}_request_dialog_open"
    last_request = st.session_state.get(state_key)
    if isinstance(last_request, dict):
        # After a successful submit the form is replaced by this state, so the
        # button visibly changes to "Request Submitted" and a second submit
        # cannot create a duplicate request. All details + receipt live in the
        # popup opened below.
        st.markdown(
            """
            <div style="border:1px solid #bbf7d0; border-radius:14px; padding:16px 18px;
                        background:#f0fdf4; margin:12px 0 10px 0;">
              <div style="font-size:1.05rem; font-weight:800; color:#166534;">✅ Request submitted</div>
              <div style="font-size:0.82rem; color:#166534; margin-top:4px;">
                Your request is with the clinic. Open the popup to see your reference,
                next steps and to upload your receipt.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Request Submitted",
            key=f"{prefix}_submitted_locked",
            disabled=True,
            use_container_width=True,
            type="primary",
        )
        open_col, new_col = st.columns([1.7, 1])
        with open_col:
            if st.button(
                "View request details / upload receipt",
                key=f"{prefix}_reopen_request_dialog",
                use_container_width=True,
            ):
                st.session_state[dialog_open_key] = True
                st.rerun()
        with new_col:
            if st.button(
                "Register another request",
                key=f"{prefix}_start_another_request",
                use_container_width=True,
            ):
                st.session_state.pop(state_key, None)
                st.session_state.pop(dialog_open_key, None)
                st.rerun()
        if st.session_state.get(dialog_open_key, False):
            _render_registration_payment_panel(last_request, prefix)
        return

    st.markdown(
        """
        <style>
            .reg-section {
                font-size: 0.74rem;
                font-weight: 800;
                color: #334155;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                margin: 14px 0 8px 0;
                display: flex;
                align-items: center;
                gap: 9px;
            }
            .reg-section::after {
                content: "";
                flex: 1;
                height: 1px;
                background: #e2e8f0;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )
    signup_role = st.selectbox(
        "Register as *",
        ["Patient", "Doctor", PUBLIC_CLINIC_SIGNUP_ROLE],
        key=f"{prefix}_role",
        help="Patient registration Rs. 280. Doctor signup free for a trial period (30% revenue share). Clinic registration Rs. 14,000 for 100 patient slots.",
    )
    is_clinic_signup = signup_role == PUBLIC_CLINIC_SIGNUP_ROLE
    is_doctor_signup = signup_role == "Doctor"
    if is_clinic_signup:
        role_title = "clinic account"
        role_subtitle = "IHS verifies your clinic registration and owner CNIC before creating the login"
    elif is_doctor_signup:
        role_title = "doctor account"
        role_subtitle = "The clinic verifies your PMDC No. and creates your doctor login"
    else:
        role_title = "patient account"
        role_subtitle = "The clinic creates your login after verifying the payment"
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:10px; margin:14px 0 2px 0;">
            <div style="width:36px; height:36px; border-radius:11px; background:#eef2ff;
                        color:#4338ca; display:flex; align-items:center; justify-content:center;
                        font-size:1.1rem; flex:none;">📝</div>
            <div>
                <div style="font-size:1rem; font-weight:800; color:#0f172a; line-height:1.2;">
                    Request your {role_title}
                </div>
                <div style="font-size:0.72rem; color:#64748b; margin-top:2px;">
                    {role_subtitle}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if is_clinic_signup:
        st.markdown(
            """
            <div style="border:1px solid #c7d2fe; border-radius:12px; padding:11px 13px;
                        background:#eef2ff; margin:8px 0 4px 0; font-size:0.8rem;
                        color:#312e81; line-height:1.6;">
              <b>What you need for a clinic signup</b><br/>
              Required: clinic name, type and registration / licence number<br/>
              Required: owner full name and owner CNIC<br/>
              Required: clinic WhatsApp / phone and email<br/>
              Required: clinic address / city, services and number of doctors<br/>
              Required: a preferred username (IHS can adjust it if it is taken)
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "Clinic registration is Rs. 14,000 for 100 patient slots (services unlock Rs. 28,000 after registration; usage limit to be confirmed). "
            "Clinic shares 20% revenue with IHS. IHS checks registration and owner CNIC before creating a Clinic ID (starts with C-)."
        )
    elif is_doctor_signup:
        st.caption(
            "Doctor signup is free for some time with 30% revenue share to IHS. AI services are charged after the trial period ends. "
            "Fields marked * are required; the clinic verifies your PMDC No. before creating your login."
        )
    else:
        st.caption(
            "Fields marked * are required. Your details are saved in the clinic's "
            "registration request record; nothing is shared publicly."
        )

    with st.form(f"{prefix}_details_form", border=False):
        if is_clinic_signup:
            st.markdown(
                '<div class="reg-section">Owner information</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="reg-section">Personal information</div>',
                unsafe_allow_html=True,
            )

        full_name = st.text_input(
            "Owner full name *" if is_clinic_signup else "Full name *",
            placeholder=(
                "Name as written on the owner CNIC"
                if is_clinic_signup
                else "As written on your CNIC"
            ),
            key=f"{prefix}_full_name",
        )
        cnic_id = st.text_input(
            "Owner CNIC number *" if is_clinic_signup else "CNIC number *",
            placeholder="12345-1234567-1",
            max_chars=15,
            help="13-digit CNIC in the format 12345-1234567-1.",
            key=f"{prefix}_cnic",
        )
        phone = st.text_input(
            ("Clinic WhatsApp / phone number *" if is_clinic_signup else "WhatsApp / phone number *"),
            placeholder="+92 300 1234567",
            help="IHS confirms the request and sends the login details on this number.",
            key=f"{prefix}_phone",
        )

        date_of_birth = None
        gender = "Prefer not to say"
        if not is_clinic_signup:
            dob_col, gender_col = st.columns([1.15, 1])
            with dob_col:
                date_of_birth = st.date_input(
                    "Date of birth *",
                    value=datetime(2000, 1, 1).date(),
                    min_value=datetime(1900, 1, 1).date(),
                    max_value=datetime.now().date(),
                    key=f"{prefix}_dob",
                )
            with gender_col:
                gender = st.selectbox(
                    "Gender *",
                    ["Male", "Female", "Other", "Prefer not to say"],
                    key=f"{prefix}_gender",
                )

        email = st.text_input(
            "Clinic email *" if is_clinic_signup else "Email *",
            placeholder="name@example.com",
            help="Used by IHS to create and confirm your login.",
            key=f"{prefix}_email",
        )

        doctor_pmdc = ""
        doctor_specialty = ""
        if is_doctor_signup:
            doctor_pmdc = st.text_input(
                "PMDC No. *",
                placeholder="e.g. 12345",
                help="Your Pakistan Medical and Dental Council registration number.",
                key=f"{prefix}_pmdc",
            )
            doctor_specialty = st.selectbox(
                "Specialty *",
                BOOKING_SPECIALTIES,
                key=f"{prefix}_doctor_specialty",
                help="This will be shown when patients book a doctor.",
            )

        clinic_name = ""
        clinic_type = ""
        clinic_registration_no = ""
        clinic_services = ""
        clinic_doctors_count = ""
        if is_clinic_signup:
            st.markdown(
                '<div class="reg-section">Clinic information</div>',
                unsafe_allow_html=True,
            )
            clinic_name = st.text_input(
                "Clinic name *",
                placeholder="e.g. City Care Clinic",
                key=f"{prefix}_clinic_name",
            )
            clinic_type_col, clinic_reg_col = st.columns([1, 1])
            with clinic_type_col:
                clinic_type = st.selectbox(
                    "Clinic type *",
                    CLINIC_TYPE_OPTIONS,
                    key=f"{prefix}_clinic_type",
                )
            with clinic_reg_col:
                clinic_registration_no = st.text_input(
                    "Registration / licence no. *",
                    placeholder="Clinic registration number",
                    key=f"{prefix}_clinic_reg_no",
                )
            clinic_services = st.text_input(
                "Services you offer *",
                placeholder="e.g. General OPD, lab, pharmacy, tele-consultation",
                key=f"{prefix}_clinic_services",
            )
            clinic_doctors_count = st.text_input(
                "Number of doctors *",
                placeholder="e.g. 4",
                key=f"{prefix}_clinic_doctors_count",
            )

        address = st.text_input(
            "Clinic address / city *" if is_clinic_signup else "Address / city",
            placeholder=(
                "Full clinic address and city"
                if is_clinic_signup
                else "City, area, full address (optional)"
            ),
            key=f"{prefix}_address",
        )

        blood_group = "Unknown"
        if not is_doctor_signup and not is_clinic_signup:
            blood_group = st.selectbox(
                "Blood group",
                ["Unknown", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"],
                key=f"{prefix}_blood",
            )

        st.markdown(
            '<div class="reg-section">Account preference</div>',
            unsafe_allow_html=True,
        )
        username = st.text_input(
            "Preferred username",
            placeholder="e.g. city_care_clinic",
            help="3-30 characters. IHS may adjust it if it is already taken.",
            key=f"{prefix}_username",
        )
        verification_text = (
            "IHS verifies your clinic registration"
            if is_clinic_signup
            else "the clinic verifies your PMDC No."
            if is_doctor_signup
            else "the clinic verifies your Rs. 280 payment"
        )
        st.caption(
            "Your login and a temporary password are sent on WhatsApp after "
            + verification_text
            + "."
        )

        emergency_name = ""
        emergency_phone = ""
        if not is_doctor_signup and not is_clinic_signup:
            st.markdown(
                '<div class="reg-section">Emergency contact <span style="text-transform:none; '
                'letter-spacing:0; font-weight:600; color:#94a3b8;">(optional)</span></div>',
                unsafe_allow_html=True,
            )
            emergency_col1, emergency_col2 = st.columns(2)
            with emergency_col1:
                emergency_name = st.text_input(
                    "Contact name", key=f"{prefix}_emergency_name"
                )
            with emergency_col2:
                emergency_phone = st.text_input(
                    "Contact number", key=f"{prefix}_emergency_phone"
                )

        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        if is_clinic_signup:
            submit_label = "Submit clinic request"
        elif is_doctor_signup:
            submit_label = "Submit doctor request"
        else:
            submit_label = "Submit registration request"
        submitted = st.form_submit_button(
            submit_label,
            use_container_width=True,
            type="primary",
        )

    if not submitted:
        return

    username_clean = normalize_username(username)
    if not all([full_name.strip(), cnic_id.strip(), phone.strip(), email.strip()]):
        st.warning("Please complete every field marked *.")
        return
    if cnic_id.strip() and not re.fullmatch(r"\d{5}-\d{7}-\d", cnic_id.strip()):
        st.warning("CNIC must use the format 12345-1234567-1.")
        return

    if is_clinic_signup:
        clinic_required = [
            clinic_name.strip(),
            clinic_type.strip(),
            clinic_registration_no.strip(),
            clinic_services.strip(),
            clinic_doctors_count.strip(),
            address.strip(),
        ]
        if not all(clinic_required):
            st.warning("Please complete every clinic field marked *.")
            return
        if not re.fullmatch(r"\d+", clinic_doctors_count.strip()):
            st.warning("Number of doctors must be a whole number.")
            return
    if is_doctor_signup:
        if not normalize_pmdc(doctor_pmdc):
            st.warning("PMDC No. is required for a doctor request.")
            return
        if not clean_text(doctor_specialty):
            st.warning("Specialty is required for a doctor request.")
            return
        if find_user_by_pmdc(normalize_pmdc(doctor_pmdc)):
            st.error("A doctor account already exists for this PMDC No.")
            return

    phone_digits = "".join(ch for ch in phone if ch.isdigit())
    if len(phone_digits) < 10:
        st.warning("Enter a valid WhatsApp / phone number with country code.")
        return
    if not valid_email(email):
        st.warning("Enter a valid email address.")
        return
    if username.strip() and not re.fullmatch(r"[a-z0-9_.-]{3,30}", username_clean):
        st.warning("Username must be 3-30 characters (letters, numbers, _, . or -).")
        return

    if is_clinic_signup:
        date_of_birth_value = ""
        age_value = ""
        gender_value = "Prefer not to say"
    else:
        today = datetime.now().date()
        date_of_birth_value = date_of_birth.isoformat()
        age_value = str(
            today.year
            - date_of_birth.year
            - ((today.month, today.day) < (date_of_birth.month, date_of_birth.day))
        )
        gender_value = gender

    try:
        request_id = create_registration_request(
            {
                "full_name": full_name.strip(),
                "cnic": cnic_id.strip(),
                "phone": phone.strip(),
                "email": email.strip(),
                "date_of_birth": date_of_birth_value,
                "age": age_value,
                "gender": gender_value,
                "address": address.strip(),
                "blood_group": "Unknown" if is_doctor_signup or is_clinic_signup else blood_group,
                "emergency_contact_name": emergency_name.strip(),
                "emergency_contact_phone": emergency_phone.strip(),
                "preferred_username": username_clean,
                "user_type": signup_role,
                "pmdc_no": normalize_pmdc(doctor_pmdc) if is_doctor_signup else "",
                "specialty": clean_text(doctor_specialty) if is_doctor_signup else "",
                "clinic_name": clinic_name.strip() if is_clinic_signup else "",
                "owner_name": full_name.strip() if is_clinic_signup else "",
                "clinic_registration_no": clinic_registration_no.strip() if is_clinic_signup else "",
                "clinic_type": clinic_type.strip() if is_clinic_signup else "",
                "clinic_services": clinic_services.strip() if is_clinic_signup else "",
                "clinic_doctors_count": clinic_doctors_count.strip() if is_clinic_signup else "",
            }
        )
    except Exception as error:
        st.error("Your request could not be saved right now. Please try again.")
        with st.expander("Technical error"):
            st.code(str(error))
        return

    st.session_state[state_key] = {
        "request_id": request_id,
        "full_name": full_name.strip(),
        "phone": phone.strip(),
        "email": email.strip(),
        "cnic": cnic_id.strip(),
        "date_of_birth": date_of_birth_value,
        "age": age_value,
        "gender": gender_value,
        "blood_group": "Unknown" if is_doctor_signup or is_clinic_signup else blood_group,
        "address": address.strip(),
        "emergency_name": emergency_name.strip(),
        "emergency_phone": emergency_phone.strip(),
        "username": username_clean,
        "user_type": signup_role,
        "pmdc_no": normalize_pmdc(doctor_pmdc) if is_doctor_signup else "",
        "specialty": clean_text(doctor_specialty) if is_doctor_signup else "",
        "clinic_name": clinic_name.strip() if is_clinic_signup else "",
        "owner_name": full_name.strip() if is_clinic_signup else "",
        "clinic_registration_no": clinic_registration_no.strip() if is_clinic_signup else "",
        "clinic_type": clinic_type.strip() if is_clinic_signup else "",
        "clinic_services": clinic_services.strip() if is_clinic_signup else "",
        "clinic_doctors_count": clinic_doctors_count.strip() if is_clinic_signup else "",
    }
    st.session_state[f"{prefix}_request_dialog_open"] = True
    st.rerun()


def _render_service_assignment_tab() -> None:
    """Admin screen for verifying payment and assigning/revoking services."""
    st.subheader("Service Assignment (Payment Verification)")
    st.caption(
        "After a payment is verified, mark the service **Active** to unlock it "
        "for the patient. Use **Pending** while awaiting confirmation and "
        "**Revoke** to block access immediately."
    )

    try:
        users = get_all_users()
    except Exception:
        users = []

    if not users:
        st.info("No patient accounts are currently visible (Google Sheets unreachable).")
        st.stop()

    user_labels = {
        f"{clean_text(user.get('user_id'))}; {clean_text(user.get('full_name')) or clean_text(user.get('username'))}": user
        for user in users
    }
    selected_label = st.selectbox(
        "Patient",
        list(user_labels.keys()),
        key="ss_patient_select",
        format_func=lambda label: label,
    )
    selected_user = user_labels.get(selected_label, {})

    service_key_options = list(SERVICE_KEY_TO_LABEL.keys())
    service_key = st.selectbox(
        "Service",
        service_key_options,
        key="ss_service_select",
        format_func=lambda key: SERVICE_KEY_TO_LABEL.get(key, key),
    )
    other_service = st.text_input(
        "Other service name (only if not listed above)",
        key="ss_other_service",
        placeholder="e.g. lab_package",
    )
    effective_service = (clean_text(other_service).lower() or service_key).strip()

    amount = st.text_input("Amount paid (e.g. 560)", key="ss_amount")
    payment_reference = st.text_input(
        "Payment reference (from receipt / payment gateway)",
        key="ss_payment_reference",
    )

    action_col, feedback_col = st.columns([2, 5])
    with action_col:
        status = None
        if st.button("✓ Mark Active", key="ss_status_active", use_container_width=True):
            status = "active"
        if st.button("◔ Mark Pending", key="ss_status_pending", use_container_width=True):
            status = "pending"
        if st.button("✕ Revoke Access", key="ss_status_revoked", use_container_width=True):
            status = "revoked"
    with feedback_col:
        if not status:
            st.caption("Select an action to save or update this service record.")
        elif not effective_service:
            st.error("Please type a non-empty service name.")
        else:
            patient_id = clean_text(selected_user.get("user_id"))
            patient_name = clean_text(selected_user.get("full_name")) or clean_text(selected_user.get("username"))
            saved = upsert_service_subscription(
                patient_id=patient_id,
                patient_name=patient_name,
                service=effective_service,
                status=status,
                amount=amount,
                payment_reference=payment_reference,
                verified_by=clean_text(st.session_state.get("current_user", {}).get("full_name")) or "admin",
            )
            if saved:
                st.success(
                    f"{SERVICE_KEY_TO_LABEL.get(effective_service, effective_service)} "
                    f"set to **{status.title()}** for {patient_name} ({patient_id})."
                )
            else:
                st.error("Could not save the service record. Check Google Sheets access.")

    st.divider()
    st.subheader("Current service records")
    records = list_service_subscriptions()
    if not records:
        st.caption("No payment/service records yet. Assign the first one above.")
        return
    display_records = [
        {
            "Patient ID": record["patient_id"],
            "Patient": record["patient_name"],
            "Service": SERVICE_KEY_TO_LABEL.get(str(record["service"]).lower(), record["service"]),
            "Status": record["status"].title(),
            "Amount": record["amount"],
            "Payment Ref": record["payment_reference"],
            "Verified By": record["verified_by"],
            "Updated At": record["updated_at"],
            "Receipt": "Uploaded" if clean_text(record.get("receipt_file")) else "N/A",
        }
        for record in records
    ]
    st.dataframe(
        pd.DataFrame(display_records),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Uploaded payment receipts")
    receipt_records = [
        record for record in records if clean_text(record.get("receipt_file"))
    ]
    if not receipt_records:
        st.caption(
            "No receipts uploaded yet. Patients can attach a receipt from the "
            "Pay popup, the payment gate, or after a Web Clinic booking."
        )
        return
    for record in receipt_records:
        receipt_path = BASE_DIR / clean_text(record["receipt_file"])
        service_label = SERVICE_KEY_TO_LABEL.get(
            str(record["service"]).lower(), record["service"]
        )
        with st.expander(
            f"{record['patient_name']} ({record['patient_id']}); "
            f"{service_label}; {record['payment_reference']}"
        ):
            st.caption(
                f"Status: **{record['status'].title()}** · Amount: "
                f"**{record['amount']}** · Uploaded: {record['updated_at']}"
            )
            if not receipt_path.is_file():
                st.warning("Receipt file is missing from this machine.")
                continue
            receipt_bytes = receipt_path.read_bytes()
            view_col, download_col = st.columns(2)
            with view_col:
                if st.button(
                    "🖼️ View receipt",
                    key=f"view_service_receipt_{record['row']}",
                    use_container_width=True,
                    type="primary",
                ):
                    _registration_receipt_dialog(
                        str(receipt_path),
                        f"{record['patient_name']} · {service_label}",
                        f"service_{record['row']}",
                    )
            with download_col:
                st.download_button(
                    "⬇️ Download receipt",
                    data=receipt_bytes,
                    file_name=receipt_path.name,
                    key=f"download_receipt_{record['row']}",
                    use_container_width=True,
                )


_CLINIC_REQUEST_COLUMNS: list[tuple[str, float]] = [
    ("Clinic", 1.5),
    ("Patient / Reference", 1.7),
    ("Preferred", 1.0),
    ("Reason", 2.1),
    ("Contact", 1.3),
    ("Action", 1.4),
]


def _render_clinic_request_row(row: dict[str, object]) -> None:
    """One Clinic-in-Box / PHC request as a table row."""
    mode = str(row.get("consultation_mode", "")).casefold()
    reference = str(row.get("appointment_id", "")).strip()
    patient_id = str(row.get("patient_id", "")).strip()
    specialty = str(row.get("specialist", "")).strip()
    reason = str(row.get("reason", "")).strip()
    date_str = str(row.get("date", "")).strip()
    created = str(row.get("created_at", "")).strip()[:19].replace("T", " ")
    status = str(row.get("status", "")).strip()
    phone = str(row.get("contact_phone", "")).strip()
    phone_digits = "".join(ch for ch in phone if ch.isdigit())
    if phone_digits.startswith("0"):
        phone_digits = "92" + phone_digits[1:]
    elif phone_digits and not phone_digits.startswith("92"):
        phone_digits = "92" + phone_digits

    clinic_name = (
        "Smart e-Health Clinic-in-Box"
        if mode == "clinic-in-box"
        else "PHC Smart Clinic"
    )
    row_key = re.sub(r"[^a-z0-9]+", "_", reference.casefold()).strip("_") or "unknown"
    fulfilled = status.casefold() == "fulfilled"

    with st.container(key=f"req_row_ccr_{row_key}"):
        cells = st.columns(
            [weight for _, weight in _CLINIC_REQUEST_COLUMNS],
            vertical_alignment="center",
        )
        with cells[0]:
            st.markdown(
                _table_cell(
                    "Clinic",
                    f'<span class="req-name">{html.escape(clinic_name)}</span>',
                    html.escape(status.title()) if status else "Pending",
                ),
                unsafe_allow_html=True,
            )
        with cells[1]:
            st.markdown(
                _table_cell(
                    "Patient / Reference",
                    f"<b>{html.escape(patient_id or 'Unknown patient')}</b>",
                    f"{html.escape(reference)} · {html.escape(created or 'N/A')}",
                ),
                unsafe_allow_html=True,
            )
        with cells[2]:
            st.markdown(
                _table_cell("Preferred", html.escape(date_str or "Not set")),
                unsafe_allow_html=True,
            )
        with cells[3]:
            st.markdown(
                _table_cell("Reason", html.escape(reason or "No reason given")),
                unsafe_allow_html=True,
            )
        with cells[4]:
            st.markdown(
                _table_cell(
                    "Contact",
                    f"<b>{html.escape(phone or 'Not provided')}</b>",
                    html.escape(specialty),
                ),
                unsafe_allow_html=True,
            )
            if phone_digits:
                wa_msg = (
                    f"Assalamualaikum! This is IHS regarding your {clinic_name} request "
                    f"{reference} (Patient: {patient_id}). "
                    f"Can you share a bit more detail so we can confirm?"
                )
                st.link_button(
                    "WhatsApp",
                    f"https://wa.me/{phone_digits}?text={wa_msg}",
                    use_container_width=True,
                )
        with cells[5]:
            if fulfilled:
                st.markdown(
                    _table_cell("Action", "✅ Fulfilled"),
                    unsafe_allow_html=True,
                )
            elif st.button(
                "✅ Mark fulfilled",
                key=f"clinicreq_done_{row_key}",
                type="primary",
                use_container_width=True,
            ):
                try:
                    cb_db = _load_chatbot_db()
                    updated = cb_db.update_appointment(
                        reference, {"status": "fulfilled"}
                    )
                    if updated:
                        st.session_state["admin_action_notice"] = (
                            f"Marked only request **{reference}** as fulfilled."
                        )
                    else:
                        st.session_state["admin_action_notice"] = (
                            f"Request {reference} could not be updated. "
                            "It may have been removed already."
                        )
                    st.rerun()
                except Exception as error:
                    st.error(f"Could not update: {error}")


def _render_clinic_requests_tab() -> None:
    """Admin view of pending Clinic-in-Box and PHC Smart Clinic requests."""
    st.markdown(_REQUEST_TABLES_CSS, unsafe_allow_html=True)
    st.subheader("Clinic Requests (Clinic-in-Box & PHC Smart Clinic)")
    st.caption(
        "Patients who requested a home service / clinical drive or an in-patient PHC visit. "
        "Open WhatsApp to confirm details, then mark fulfilled."
    )

    try:
        cb_db = _load_chatbot_db()
        records = cb_db.get_appointments() if hasattr(cb_db, "get_appointments") else []
    except Exception as error:
        st.warning(f"Could not load requests: {error}")
        records = []

    modes = {"clinic-in-box", "phc-smart-clinic"}
    requests = [
        r
        for r in (records or [])
        if str(r.get("consultation_mode", "")).casefold() in modes
    ]
    missing_reference = [
        r for r in requests if not str(r.get("appointment_id", "")).strip()
    ]
    requests = [r for r in requests if str(r.get("appointment_id", "")).strip()]

    if not requests:
        st.info("No clinic requests yet.")
        return
    if missing_reference:
        st.warning(
            f"Skipped {len(missing_reference)} request(s) without a reference; "
            "they cannot be updated safely."
        )

    requests.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
    with st.container(key="req_table_ccr"):
        _request_table_header("ccr", _CLINIC_REQUEST_COLUMNS)
        for row in requests:
            _render_clinic_request_row(row)


def _render_commissions_tab() -> None:
    """Admin view of IHS 20% doctor consultation commissions."""
    st.subheader("IHS Commission Tracker (20% of Doctor Consultation Fees)")
    st.caption(
        "Every booked consultation line collects an IHS commission. Your 20% share of "
        "every consultation settles here; once the clinic pays you, mark them paid."
    )
    commissions = list_commissions()
    if not commissions:
        st.info("No commission records yet; they are created when a patient books a consultation.")
        return

    total_owed = sum(
        float(re.sub(r"[^0-9.]", "", c.get("commission") or "0") or 0)
        for c in commissions
        if str(c.get("status", "")).lower() != "paid"
    )
    paid_total = sum(
        float(re.sub(r"[^0-9.]", "", c.get("commission") or "0") or 0)
        for c in commissions
        if str(c.get("status", "")).lower() == "paid"
    )
    fee_total = sum(
        float(re.sub(r"[^0-9.]", "", c.get("fee") or "0") or 0)
        for c in commissions
    )
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.metric("Total fee booked", f"PKR {fee_total:,.0f}")
    with col_b:
        st.metric("IHS 20% earned (all)", f"PKR {fee_total * 0.2:,.0f}")
    with col_c:
        st.metric("Outstanding (unpaid)", f"PKR {total_owed:,.0f}")

    rows = []
    for idx, row in enumerate(commissions):
        rows.append(
            {
                "Booking": row["booking_id"],
                "Date": row["date"],
                "Patient": row["patient_id"],
                "Doctor": row["doctor_name"] or row["doctor_id"],
                "Service": SERVICE_KEY_TO_LABEL.get(row["service"].lower(), row["service"]),
                "Fee (PKR)": str(row.get("fee") or "").strip() or "0",
                "IHS 20% (PKR)": str(row.get("commission") or "").strip() or "0",
                "Status": row["status"].title() if row["status"] else "Unpaid",
                "#": idx,
            }
        )
    st.dataframe(
        pd.DataFrame(rows).drop(columns=["#"]),
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("#### Mark as paid")
    remaining = [r for r in commissions if str(r.get("status", "")).lower() != "paid"]
    if not remaining:
        st.success("All commissions are marked paid ✅")
        return
    st.caption(
        "Use a row's “Mark paid” button to settle only that booking. The separate "
        "bulk button below is the only action that marks every outstanding commission."
    )
    if st.button("✅ Bulk: mark ALL outstanding commissions as paid",
                 key="commission_paid_all",
                 use_container_width=True, type="primary"):
        failed = []
        for row in remaining:
            if not mark_commission_status(row["row"], "paid"):
                failed.append(row["booking_id"])
        if failed:
            st.error("Some rows could not be updated: " + ", ".join(failed))
        else:
            st.session_state["admin_action_notice"] = (
                f"Bulk action: marked all {len(remaining)} outstanding commissions as paid."
            )
        st.rerun()
    for row in remaining:
        commission_value = str(row.get("commission") or "").strip() or "0"
        label = f"{row['booking_id']}; {row['service']}; PKR {commission_value} ({row['patient_id']})"
        if st.button(f"Mark paid; {label}",
                     key=f"commission_paid_{row['row']}"):
            if mark_commission_status(row["row"], "paid"):
                st.session_state["admin_action_notice"] = (
                    f"Marked only booking **{row['booking_id']}** as paid."
                )
                st.rerun()
            else:
                st.error(f"Booking {row['booking_id']} could not be updated.")


@st.dialog("Account details", width="medium")
def _account_details_dialog(user: dict[str, str], key_suffix: str) -> None:
    """View, edit, resend credentials for, or delete one approved account."""
    user_id = clean_text(user.get("user_id"))
    name = clean_text(user.get("full_name")) or clean_text(user.get("username")) or "Account"
    role = clean_text(user.get("user_type")) or "Patient"
    is_doctor = role.casefold() == "doctor"
    id_label = "Doctor ID" if is_doctor else "Patient ID"
    login = _approved_login_for(user_id)
    username = login.get("username") or clean_text(user.get("username"))
    temp_password = login.get("temp_password")
    if not temp_password and is_doctor:
        # Doctors created directly by the admin use their PMDC No. as password.
        temp_password = clean_text(user.get("username")) or clean_text(user.get("pmdc_no"))

    st.markdown(
        f"""
        <div style="border:1px solid #dbe4f0; border-radius:14px; padding:14px 16px;
                    background:linear-gradient(120deg,#eef4ff,#f8fafc); margin-bottom:10px;">
          <div style="font-size:1.1rem; font-weight:800; color:#0f172a;">{html.escape(name)}</div>
          <div style="font-size:0.82rem; color:#475569; margin-top:3px;">
            {id_label}: <code>{html.escape(user_id)}</code> · {html.escape(role)}
            {(" · PMDC " + html.escape(clean_text(user.get("pmdc_no")) or "N/A")) if is_doctor else ""}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Login details")
    left, right = st.columns(2)
    with left:
        st.markdown(f"**{id_label}:** `{user_id or 'N/A'}`")
        st.markdown(f"**Username:** `{username or 'N/A'}`")
    with right:
        if temp_password:
            st.markdown(f"**Temporary password:** `{temp_password}`")
            st.caption("Share this only with the account owner.")
        else:
            st.info("No temporary password was saved for this account.")
    specialty = clean_text(user.get("specialty"))
    if is_doctor and specialty:
        st.markdown(f"**Specialty:** {specialty}")

    if temp_password:
        import urllib.parse
        phone = login.get("phone") or clean_text(user.get("contact_info"))
        digits = "".join(ch for ch in phone if ch.isdigit())
        if digits.startswith("0"):
            digits = "92" + digits[1:]
        elif digits and not digits.startswith("92"):
            digits = "92" + digits
        message = (
            f"Assalamualaikum {name}, your IHS {'doctor' if is_doctor else 'patient'} account is ready.\n"
            f"{id_label}: {user_id}\n"
            f"Username: {username}\n"
            f"Temporary password: {temp_password}\\n"
            "Please log in and change your password. JazakAllah."
        )
        if digits:
            st.link_button(
                "Send login details on WhatsApp",
                "https://wa.me/" + digits + "?text=" + urllib.parse.quote(message),
                use_container_width=True,
            )

    st.markdown("---")
    with st.expander("Edit account details", expanded=False):
        with st.form(f"acct_edit_{key_suffix}"):
            e1, e2 = st.columns(2)
            with e1:
                edit_name = st.text_input("Full name", value=clean_text(user.get("full_name")), key=f"ae_name_{key_suffix}")
                edit_email = st.text_input("Email", value=clean_text(user.get("email")), key=f"ae_email_{key_suffix}")
                edit_phone = st.text_input("Phone / WhatsApp", value=clean_text(user.get("contact_info")), key=f"ae_phone_{key_suffix}")
                edit_cnic = st.text_input("CNIC", value=clean_text(user.get("cnic_id")), key=f"ae_cnic_{key_suffix}")
            with e2:
                edit_gender = st.text_input("Gender", value=clean_text(user.get("gender")), key=f"ae_gender_{key_suffix}")
                edit_age = st.text_input("Age", value=clean_text(user.get("age")), key=f"ae_age_{key_suffix}")
                edit_dob = st.text_input("Date of birth (YYYY-MM-DD)", value=clean_text(user.get("date_of_birth")), key=f"ae_dob_{key_suffix}")
                edit_clinic = st.text_input("Clinic ID(s)", value=clean_text(user.get("clinic_id")), key=f"ae_clinic_{key_suffix}")
            e3, e4 = st.columns(2)
            with e3:
                edit_pmdc = st.text_input("PMDC No.", value=clean_text(user.get("pmdc_no")), key=f"ae_pmdc_{key_suffix}")
            with e4:
                edit_specialty = st.text_input("Specialty", value=clean_text(user.get("specialty")), key=f"ae_specialty_{key_suffix}")
            edit_address = st.text_area("Address", value=clean_text(user.get("address")), height=70, key=f"ae_address_{key_suffix}")
            edit_blood = st.text_input("Blood group", value=clean_text(user.get("blood_group")), key=f"ae_blood_{key_suffix}")
            new_password = st.text_input(
                "New temporary password (leave blank to keep the current one)",
                type="password", key=f"ae_newpw_{key_suffix}",
            )
            save_changes = st.form_submit_button("Save changes", type="primary", use_container_width=True)

        if save_changes:
            changed = {
                "full_name": edit_name, "email": edit_email, "contact_info": edit_phone,
                "cnic_id": edit_cnic, "gender": edit_gender, "age": edit_age,
                "date_of_birth": edit_dob, "clinic_id": edit_clinic, "pmdc_no": edit_pmdc,
                "specialty": edit_specialty, "address": edit_address, "blood_group": edit_blood,
            }
            changed = {k: v for k, v in changed.items() if v != clean_text(user.get(k, ""))}
            ok = True
            if changed:
                ok = update_user_fields(user_id, changed)
            if new_password.strip():
                if len(new_password.strip()) < 8:
                    st.warning("The new temporary password must be at least 8 characters.")
                    ok = False
                else:
                    try:
                        reset_password_by_user_id(user_id, username or clean_text(user.get("email")), new_password.strip())
                        if login.get("request_id"):
                            update_registration_request(login["request_id"], temp_password=new_password.strip())
                    except Exception as error:
                        st.error(f"Password could not be updated: {error}")
                        ok = False
            if ok:
                st.session_state["admin_action_notice"] = f"Updated account {user_id}."
                st.rerun()

    st.markdown("---")
    st.subheader("Delete account")
    st.caption("This permanently removes the login. Registration requests and reports are not deleted.")
    really_delete = st.checkbox(
        "I understand this cannot be undone", key=f"acct_del_confirm_{key_suffix}"
    )
    delete_col, close_col = st.columns([1, 1])
    with delete_col:
        if st.button(
            "Delete account", key=f"acct_delete_{key_suffix}",
            disabled=not really_delete, use_container_width=True,
        ):
            if delete_user(user_id):
                st.session_state["account_detail_user_id"] = ""
                st.session_state["admin_action_notice"] = f"Deleted account {user_id} ({name})."
                st.rerun()
            st.error("Could not delete this account. Refresh and try again.")
    with close_col:
        if st.button("Close", key=f"acct_close_{key_suffix}", use_container_width=True):
            st.session_state["account_detail_user_id"] = ""
            st.rerun()


def _render_patient_records_tab() -> None:
    """Full signup details stored in the app; the admin's source of truth."""
    st.subheader("Patient Records (registration details)")
    st.caption(
        "Everything patients submitted at signup is stored here. The WhatsApp "
        "message is only a heads-up; this record is the source of truth."
    )
    try:
        users = get_all_users()
    except Exception as error:
        st.error("Patient records could not be loaded right now.")
        with st.expander("Technical error"):
            st.code(str(error))
        return

    query = clean_text(
        st.text_input(
            "Search by Patient ID, name, CNIC or phone",
            key="patient_records_search",
        )
    ).casefold()

    status_by_id: dict[str, str] = {}
    try:
        for record in list_service_subscriptions():
            if clean_text(record.get("service")).casefold() == "registration":
                status_by_id[clean_text(record["patient_id"]).casefold()] = clean_text(
                    record.get("status")
                )
    except Exception:
        pass

    approved_requests: list[dict[str, object]] = []
    try:
        approved_requests = [
            record
            for record in list_registration_requests()
            if clean_text(record.get("status")).casefold() == "approved"
            and clean_text(record.get("username"))
            and clean_text(record.get("user_type")).casefold() != "doctor"
        ]
    except Exception:
        approved_requests = []
    login_by_patient = {
        clean_text(record.get("patient_id")).casefold(): record
        for record in approved_requests
        if clean_text(record.get("patient_id"))
    }

    rows: list[dict[str, str]] = []
    for user in users:
        user_id = clean_text(user.get("user_id"))
        role_key = clean_text(user.get("user_type")).casefold()
        if role_key not in {"", "patient"}:
            continue
        name = clean_text(user.get("full_name")) or clean_text(user.get("username"))
        cnic = clean_text(user.get("cnic_id"))
        phone = clean_text(user.get("contact_info"))
        haystack = f"{user_id} {name} {cnic} {phone}".casefold()
        if query and query not in haystack:
            continue
        emergency = " / ".join(
            value
            for value in (
                clean_text(user.get("emergency_contact_name")),
                clean_text(user.get("emergency_contact_phone")),
            )
            if value
        )
        rows.append(
            {
                "Patient ID": user_id,
                "Name": name,
                "Type": clean_text(user.get("user_type")),
                "CNIC": cnic,
                "Phone / WhatsApp": phone,
                "Email": clean_text(user.get("email")),
                "Date of birth": clean_text(user.get("date_of_birth")),
                "Age": clean_text(user.get("age")),
                "Gender": clean_text(user.get("gender")),
                "Blood group": clean_text(user.get("blood_group")),
                "Address": clean_text(user.get("address")),
                "Emergency contact": emergency,
                "Login user": clean_text(
                    login_by_patient.get(user_id.casefold(), {}).get("username")
                ),
                "Temp password": clean_text(
                    login_by_patient.get(user_id.casefold(), {}).get("temp_password")
                ),
                "Registration": clean_text(status_by_id.get(user_id.casefold())).title()
                or "N/A",
            }
        )

    if not rows:
        st.info("No patient records match your search.")
        return
    st.caption(f"Showing {len(rows)} patient record(s). Click a record to view, edit or delete it.")
    for row in rows:
        with st.container(border=True):
            detail_col, open_col = st.columns([6, 1.2])
            with detail_col:
                st.markdown(
                    '<div class="ihs-patient-card" style="background:#ffffff;border-radius:10px;padding:6px 8px;">'
                    f'<div style="font-size:0.94rem;font-weight:700;color:#0f172a;">'
                    f"{html.escape(row['Name'])} "
                    f'<code style="color:#4338ca;font-size:0.82rem;">{html.escape(row["Patient ID"])}</code>'
                    f" &middot; {html.escape(row['Phone / WhatsApp'] or 'no phone')}</div>"
                    f'<div style="font-size:0.76rem;color:#64748b;margin-top:3px;">'
                    f"CNIC: {html.escape(row['CNIC'] or 'N/A')} &middot; "
                    f"Email: {html.escape(row['Email'] or 'N/A')} &middot; "
                    f"Reg: {html.escape(row['Registration'])} &middot; "
                    f"Login: {html.escape(row['Login user'] or 'N/A')}</div>"
                    "</div>",
                    unsafe_allow_html=True,
                )
            with open_col:
                row_key = re.sub(r"[^a-z0-9]+", "_", row["Patient ID"].casefold()).strip("_")
                if st.button("Open details", key=f"open_patient_{row_key}", use_container_width=True):
                    st.session_state["account_detail_user_id"] = row["Patient ID"]
                    st.rerun()

    if approved_requests:
        st.caption(
            "Login user and Temp password come from the approved registration "
            "requests, so you can resend them any time."
        )
        with st.expander(f"📲 Resend login details ({len(approved_requests)})"):
            options: dict[str, dict[str, object]] = {}
            for record in approved_requests:
                label = (
                    f"{clean_text(record.get('full_name')) or 'Patient'} · "
                    f"{clean_text(record.get('patient_id')) or 'N/A'} · "
                    f"{clean_text(record.get('request_id'))}"
                )
                options[label] = record
            chosen = st.selectbox(
                "Choose a patient",
                list(options),
                key="records_resend_patient",
                label_visibility="collapsed",
            )
            record = options[chosen]
            phone_digits = "".join(
                ch for ch in clean_text(record.get("phone")) if ch.isdigit()
            )
            if phone_digits.startswith("0"):
                phone_digits = "92" + phone_digits[1:]
            elif phone_digits and not phone_digits.startswith("92"):
                phone_digits = "92" + phone_digits
            credentials_message = (
                f"Assalamualaikum {clean_text(record.get('full_name'))}, your IHS "
                "patient account is ready.\n"
                f"Patient ID: {clean_text(record.get('patient_id'))}\n"
                f"Username: {clean_text(record.get('username'))}\n"
                f"Temporary password: {clean_text(record.get('temp_password'))}\n"
                "Please log in and change your password. JazakAllah."
            )
            if phone_digits:
                import urllib.parse

                st.link_button(
                    "📲 Open WhatsApp with login details",
                    "https://wa.me/"
                    + phone_digits
                    + "?text="
                    + urllib.parse.quote(credentials_message),
                    use_container_width=True,
                    key="records_resend_whatsapp",
                )
            else:
                st.caption("No usable phone number is stored for this patient.")


def _approve_one_registration_request(
    row: dict[str, object],
    receipt_value: str,
    whatsapp_verified: bool,
    whatsapp_ref: str,
) -> dict[str, str]:
    """Create the account for exactly one registration request.

    The sheet row number captured from the clicked card is used for every
    write, so approving one request can never silently update another row.
    """
    import secrets
    import urllib.parse

    request_id = clean_text(row.get("request_id"))
    row_number = int(row.get("row") or 0)
    if not request_id or not row_number:
        raise ValueError("This request could not be identified. Please refresh and try again.")

    request_user_type = clean_text(row.get("user_type"))
    is_doctor = request_user_type.casefold() == "doctor"
    is_clinic = is_clinic_user_type(request_user_type)
    pmdc_no = normalize_pmdc(clean_text(row.get("pmdc_no")))
    if is_doctor:
        if not pmdc_no:
            raise ValueError(
                "This doctor request has no PMDC No. Use Edit to add it first."
            )
        if find_user_by_pmdc(pmdc_no):
            raise ValueError(f"A doctor account already exists for PMDC {pmdc_no}.")
    elif not is_clinic and not receipt_value and not whatsapp_verified:
        raise ValueError(
            "Verify the bank transfer first; upload a receipt or confirm the "
            "WhatsApp payment above."
        )

    if not is_doctor and not is_clinic and not receipt_value:
        note = (
            "Payment verified on WhatsApp by admin. "
            f"Reference: {whatsapp_ref or 'confirmed by admin'}"
        )
        previous_notes = clean_text(row.get("notes"))
        if previous_notes and previous_notes not in note:
            note = f"{previous_notes}; {note}"
        if not update_registration_request(
            request_id, row_number=row_number, notes=note
        ):
            raise RuntimeError("The verification note could not be saved.")

    if is_clinic:
        stored_user_type = clean_text(row.get("clinic_type"))
        if (
            not stored_user_type
            or stored_user_type not in USER_TYPE_OPTIONS
            or not is_clinic_user_type(stored_user_type)
        ):
            stored_user_type = "Smart Clinic"
    else:
        stored_user_type = "Doctor" if is_doctor else "Patient"

    requested_username = clean_text(row.get("preferred_username"))
    if requested_username:
        username = requested_username
    elif is_clinic:
        username = f"clinic{re.sub(r'[^0-9]', '', request_id)[-6:]}"
    elif is_doctor:
        username = f"doctor{re.sub(r'[^0-9]', '', request_id)[-6:]}"
    else:
        username = f"patient{re.sub(r'[^0-9]', '', request_id)[-6:]}"
    temp_password = secrets.token_urlsafe(6)

    requester_name = clean_text(row.get("full_name"))
    clinic_name_value = clean_text(row.get("clinic_name"))
    owner_name_value = clean_text(row.get("owner_name")) or requester_name
    account_name = clinic_name_value if is_clinic else requester_name

    user = create_user(
        account_name or ("Clinic" if is_clinic else "Doctor" if is_doctor else "Patient"),
        clean_text(row.get("email")),
        username,
        temp_password,
        stored_user_type,
        clean_text(row.get("gender")) or "Prefer not to say",
        profile={
            "age": clean_text(row.get("age")),
            "date_of_birth": clean_text(row.get("date_of_birth")),
            "contact_info": clean_text(row.get("phone")),
            "cnic_id": clean_text(row.get("cnic")),
            "address": clean_text(row.get("address")),
            "blood_group": clean_text(row.get("blood_group")),
            "emergency_contact_name": clean_text(row.get("emergency_contact_name")),
            "emergency_contact_phone": clean_text(row.get("emergency_contact_phone")),
            "pmdc_no": pmdc_no if is_doctor else "",
            "clinic_id": DEFAULT_CLINIC_ID,
            "specialty": clean_text(row.get("specialty")) if is_doctor else "",
            "clinic_name": clinic_name_value if is_clinic else "",
            "owner_name": owner_name_value if is_clinic else "",
            "clinic_registration_no": clean_text(row.get("clinic_registration_no")) if is_clinic else "",
            "clinic_type": clean_text(row.get("clinic_type")) if is_clinic else "",
            "clinic_services": clean_text(row.get("clinic_services")) if is_clinic else "",
            "clinic_doctors_count": clean_text(row.get("clinic_doctors_count")) if is_clinic else "",
        },
    )
    user_id = clean_text(user.get("user_id"))
    if not user_id:
        raise RuntimeError("The account could not be created.")

    if not is_doctor and not is_clinic:
        upsert_service_subscription(
            patient_id=user_id,
            patient_name=requester_name,
            service="registration",
            status="active",
            amount="280",
            payment_reference=request_id,
            verified_by=clean_text(
                st.session_state.get("current_user", {}).get("full_name")
            )
            or "admin",
            receipt_file=receipt_value,
        )
    if not update_registration_request(
        request_id,
        row_number=row_number,
        status="approved",
        patient_id=user_id,
        username=username,
        temp_password=temp_password,
    ):
        raise RuntimeError(
            "The account was created but the request status could not be saved. "
            f"Refresh and check request {request_id} before approving it again."
        )

    phone_number = "".join(ch for ch in clean_text(row.get("phone")) if ch.isdigit())

    if is_clinic:
        credentials_message = (
            f"Assalamualaikum {owner_name_value}, your IHS clinic account is ready.\n"
            f"Clinic: {clinic_name_value}\n"
            f"Clinic ID: {user_id}\n"
            f"Owner: {owner_name_value}\n"
            f"Username: {username}\n"
            f"Temporary password: {temp_password}\n"
            "Please log in and change your password. JazakAllah."
        )
        return {
            "message": (
                f"Approved **{request_id}** - clinic account created. "
                f"Clinic ID: **{user_id}** - Username: **{username}** - "
                f"Temporary password: **{temp_password}**"
            ),
            "wa_url": f"https://wa.me/{phone_number}?text={urllib.parse.quote(credentials_message)}",
        }

    if is_doctor:
        credentials_message = (
            f"Assalamualaikum {requester_name}, your IHS doctor account is ready.\n"
            f"Doctor ID: {user_id}\n"
            f"PMDC No.: {pmdc_no}\n"
            f"Username: {username}\n"
            f"Temporary password: {temp_password}\n"
            "Please log in and change your password. JazakAllah."
        )
        return {
            "message": (
                f"Approved **{request_id}** - doctor account created. "
                f"Doctor ID: **{user_id}** - Username: **{username}** - "
                f"Temporary password: **{temp_password}**"
            ),
            "wa_url": f"https://wa.me/{phone_number}?text={urllib.parse.quote(credentials_message)}",
        }

    credentials_message = (
        f"Assalamualaikum {requester_name}, your IHS patient account is ready.\n"
        f"Patient ID: {user_id}\n"
        f"Username: {username}\n"
        f"Temporary password: {temp_password}\n"
        "Please log in and change your password. JazakAllah."
    )
    return {
        "message": (
            f"Approved **{request_id}** - the patient is now in Patient Records. "
            f"Patient ID: **{user_id}** - Username: **{username}** - "
            f"Temporary password: **{temp_password}**"
        ),
        "wa_url": f"https://wa.me/{phone_number}?text={urllib.parse.quote(credentials_message)}",
    }


@st.dialog("Payment receipt", width="large")
def _registration_receipt_dialog(
    receipt_path: str, title: str, key_suffix: str
) -> None:
    """Show a receipt full-size in a popup instead of a squeezed inline image."""
    import streamlit.components.v1 as components

    path = Path(receipt_path)
    st.markdown(f"**{title}**")
    if not path.is_file():
        st.warning("Receipt file is missing from this machine.")
        return

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        components.html(
            '<iframe src="data:application/pdf;base64,'
            + encoded
            + '" style="width:100%;height:70vh;border:0;border-radius:12px;"></iframe>',
            height=620,
        )
    elif suffix in {".jpg", ".jpeg", ".png", ".webp"}:
        st.image(str(path), use_container_width=True)
    else:
        st.info("Preview is not available for this file type. Download it to open.")

    st.download_button(
        "⬇️ Download receipt",
        data=path.read_bytes(),
        file_name=path.name,
        key=f"receipt_dialog_download_{key_suffix}",
        use_container_width=True,
    )


_REQUEST_TABLES_CSS = """
<style>
    /* Table-style grid: one header row, one row per request, visible cells. */
    div[class*="st-key-req_table_"] {
        gap: 0 !important;
    }
    /* ---------- Header row ---------- */
    div[class*="st-key-req_head_"] {
        background: #eef2f7 !important;
        border: 1px solid #dbe3ee !important;
        border-radius: 10px 10px 0 0 !important;
        padding: 0 !important;
        min-height: 2.3rem !important;
    }
    /* Centre the labels and let long ones (BLOOD, ADDRESS / EMERGENCY)
       wrap onto a second line without spilling over the first row. */
    div[class*="st-key-req_head_"] > div[data-testid="stLayoutWrapper"],
    div[class*="st-key-req_head_"] > div[data-testid="stLayoutWrapper"]
        > div[data-testid="stHorizontalBlock"] {
        min-height: 2.3rem !important;
    }
    div[class*="st-key-req_head_"] > div[data-testid="stLayoutWrapper"]
        > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
        display: flex !important;
        align-items: center !important;
    }
    div[class*="st-key-req_head_"] > div[data-testid="stLayoutWrapper"]
        > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]
        > div[data-testid="stVerticalBlock"] {
        justify-content: center !important;
    }
    div[class*="st-key-req_head_"] [data-testid="stMarkdownContainer"] {
        margin-bottom: 0 !important;
    }
    /* The same negative margin collapses text-only rows to a bare line. */
    div[class*="st-key-req_row_"] [data-testid="stMarkdownContainer"] {
        margin-bottom: 0 !important;
    }
    div[class*="st-key-req_row_"] > div[data-testid="stLayoutWrapper"]
        > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
        min-height: 2.1rem;
    }
    div[class*="st-key-req_head_"] .req-th {
        font-size: 0.66rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #475569;
        line-height: 1.2;
    }
    /* ---------- Request rows ---------- */
    div[class*="st-key-req_row_"] {
        background: #ffffff !important;
        border: 1px solid #dbe3ee !important;
        border-top: 0 !important;
        border-radius: 0 !important;
        padding: 0 !important;
    }
    /* Vertical lines between the columns (direct children only, so the small
       action buttons inside a cell never get extra borders). */
    div[class*="st-key-req_head_"] > div[data-testid="stLayoutWrapper"]
        > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
    div[class*="st-key-req_row_"] > div[data-testid="stLayoutWrapper"]
        > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
        padding: 6px 10px !important;
        border-right: 1px solid #e2e8f0 !important;
        min-width: 0 !important;
    }
    div[class*="st-key-req_head_"] > div[data-testid="stLayoutWrapper"]
        > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child,
    div[class*="st-key-req_row_"] > div[data-testid="stLayoutWrapper"]
        > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child {
        border-right: 0 !important;
    }
    /* Tight stack inside every cell. */
    div[class*="st-key-req_head_"] div[data-testid="stColumn"]
        > div[data-testid="stVerticalBlock"],
    div[class*="st-key-req_row_"] div[data-testid="stColumn"]
        > div[data-testid="stVerticalBlock"] {
        gap: 0.25rem !important;
    }
    div[class*="st-key-req_row_"] div[data-testid="stColumn"]
        > div[data-testid="stVerticalBlock"] > div[data-testid="stLayoutWrapper"] {
        margin: 0 !important;
    }
    /* ---------- Cell text ---------- */
    div[class*="st-key-req_row_"] .req-cell {
        font-size: 0.79rem;
        color: #475569;
        line-height: 1.35;
        overflow-wrap: anywhere;
    }
    div[class*="st-key-req_row_"] .req-cell p,
    div[class*="st-key-req_head_"] .req-th p {
        margin: 0 !important;
    }
    div[class*="st-key-req_row_"] .req-name {
        font-size: 0.85rem;
        font-weight: 800;
        color: #0f172a;
    }
    div[class*="st-key-req_row_"] .req-sub {
        display: block;
        margin-top: 1px;
        font-size: 0.7rem;
        color: #64748b;
    }
    div[class*="st-key-req_row_"] .req-pill {
        display: inline-block;
        font-size: 0.58rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        color: #b45309;
        background: #fef3c7;
        border: 1px solid #fde68a;
        padding: 0 6px;
        border-radius: 999px;
        vertical-align: 1px;
    }
    div[class*="st-key-req_row_"] .req-pill-doc {
        color: #4338ca;
        background: #eef2ff;
        border-color: #c7d2fe;
    }
    div[class*="st-key-req_row_"] .req-pill-clinic {
        color: #047857;
        background: #ecfdf5;
        border-color: #a7f3d0;
    }
    div[class*="st-key-req_row_"] .req-pill-ok {
        color: #047857;
        background: #d1fae5;
        border-color: #a7f3d0;
    }
    div[class*="st-key-req_row_"] .req-pill-bad {
        color: #b91c1c;
        background: #fee2e2;
        border-color: #fecaca;
    }
    div[class*="st-key-req_row_"] .req-lab {
        display: none;
    }
    div[class*="st-key-req_row_"] .req-noreceipt {
        font-size: 0.68rem;
        color: #94a3b8;
        text-align: center;
        padding: 6px 0;
    }
    /* ---------- Buttons ---------- */
    div[class*="st-key-req_row_"] [data-testid="stButton"] {
        margin: 0 !important;
    }
    div[class*="st-key-req_row_"] [data-testid^="stBaseButton-primary"] {
        background: #2563eb !important;
        border-color: #2563eb !important;
        color: #ffffff !important;
        min-height: 1.85rem !important;
        padding: 0.1rem 0.5rem !important;
    }
    div[class*="st-key-req_row_"] [data-testid^="stBaseButton-primary"] p {
        color: #ffffff !important;
        font-size: 0.76rem !important;
        font-weight: 700 !important;
    }
    div[class*="st-key-req_row_"] [data-testid^="stBaseButton-primary"]:hover {
        background: #1d4ed8 !important;
        border-color: #1d4ed8 !important;
    }
    div[class*="st-key-req_row_"] [data-testid^="stBaseButton-secondary"] {
        background: #eff6ff !important;
        border-color: #bfdbfe !important;
        min-height: 1.85rem !important;
        padding: 0.1rem 0.4rem !important;
    }
    div[class*="st-key-req_row_"] [data-testid^="stBaseButton-secondary"] p {
        color: #1d4ed8 !important;
        font-size: 0.74rem !important;
        font-weight: 700 !important;
    }
    div[class*="st-key-req_row_"] [data-testid^="stBaseButton-secondary"]:hover {
        background: #dbeafe !important;
        border-color: #93c5fd !important;
    }
    /* Delete stays visibly destructive. */
    div[class*="st-key-req_del_"] [data-testid^="stBaseButton-secondary"] {
        background: #fff1f2 !important;
        border-color: #fecdd3 !important;
    }
    div[class*="st-key-req_del_"] [data-testid^="stBaseButton-secondary"] p {
        color: #b91c1c !important;
    }
    div[class*="st-key-req_del_"] [data-testid^="stBaseButton-secondary"]:hover {
        background: #ffe4e6 !important;
        border-color: #fda4af !important;
    }
    /* ---------- Edit expander stays inside the row ---------- */
    div[class*="st-key-req_row_"] [data-testid="stExpander"] {
        margin: 0 8px 6px !important;
    }
    div[class*="st-key-req_row_"] [data-testid="stExpander"] details {
        background: #f8fafc !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 8px !important;
    }
    div[class*="st-key-req_row_"] [data-testid="stExpander"] summary {
        padding: 4px 10px !important;
        font-size: 0.78rem !important;
    }
    /* Keep action buttons at their natural height; a nested container would
       otherwise stretch to fill the whole cell. */
    div[class*="st-key-req_row_"] [data-testid="stButton"] {
        flex: 0 0 auto !important;
    }
    div[class*="st-key-req_del_"] {
        flex: 0 0 auto !important;
        height: auto !important;
    }
    div[class*="st-key-req_del_"] button {
        height: 1.85rem !important;
        min-height: 1.85rem !important;
    }
    /* ---------- Phones: stack the cells as labelled blocks ---------- */
    @media (max-width: 820px) {
        div[class*="st-key-req_table_"] {
            gap: 0.55rem !important;
        }
        div[class*="st-key-req_head_"] {
            display: none !important;
        }
        div[class*="st-key-req_row_"] {
            border-top: 1px solid #dbe3ee !important;
            border-radius: 12px !important;
        }
        div[class*="st-key-req_row_"] > div[data-testid="stLayoutWrapper"]
            > div[data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
        }
        div[class*="st-key-req_row_"] > div[data-testid="stLayoutWrapper"]
            > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            flex: 1 1 100% !important;
            width: 100% !important;
            border-right: 0 !important;
            border-bottom: 1px dashed #eef2f7 !important;
            padding: 5px 12px !important;
        }
        div[class*="st-key-req_row_"] > div[data-testid="stLayoutWrapper"]
            > div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child {
            border-bottom: 0 !important;
        }
        div[class*="st-key-req_row_"] .req-lab {
            display: inline !important;
            margin-right: 6px;
            font-size: 0.58rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #94a3b8;
        }
    }
</style>
"""


# Column headers + relative widths for the registration table.
_REGISTRATION_COLUMNS: list[tuple[str, float]] = [
    ("Requester", 2.0),
    ("Contact", 1.75),
    ("CNIC", 1.15),
    ("Birth", 1.3),
    ("Blood", 0.65),
    ("Address / Emergency", 1.55),
    ("Username", 1.1),
    ("Action", 2.2),
]
_REGISTRATION_COLUMN_WEIGHTS = [weight for _, weight in _REGISTRATION_COLUMNS]


def _table_cell(label: str, value_html: str, sub_html: str = "") -> str:
    """One table cell; the label only appears on phone screens."""
    sub = f'<span class="req-sub">{sub_html}</span>' if sub_html else ""
    return (
        f'<div class="req-cell"><span class="req-lab">{html.escape(label)}</span>'
        f"{value_html}{sub}</div>"
    )


def _status_pill(status: str) -> str:
    """Coloured status pill shared by the clinic request tables."""
    key = clean_text(status).casefold()
    css = "req-pill"
    if key == "approved":
        css += " req-pill-ok"
    elif key == "rejected":
        css += " req-pill-bad"
    return f'<span class="{css}">{html.escape(clean_text(status).title() or "Pending")}</span>'


def _request_table_header(table: str, columns: list[tuple[str, float]]) -> None:
    """Header row for a request table; `table` keeps each header's keys unique."""
    with st.container(key=f"req_head_{table}"):
        header = st.columns([weight for _, weight in columns], vertical_alignment="bottom")
        for column, (label, _) in zip(header, columns):
            with column:
                st.markdown(
                    f'<div class="req-th">{html.escape(label)}</div>',
                    unsafe_allow_html=True,
                )


@st.dialog("Delete request", width="small")
def _registration_delete_dialog(
    request_id: str, row_number: int, name: str
) -> None:
    """Confirm once, then permanently delete the request."""
    st.markdown(f"Delete **{name}**'s request `{request_id}`?")
    st.caption(
        "This removes the request from the list and cannot be undone. "
        "A login created from an earlier approval is not deleted."
    )
    cancel_col, delete_col = st.columns(2)
    with cancel_col:
        if st.button(
            "Cancel",
            key=f"cancel_delete_{request_id}",
            use_container_width=True,
        ):
            st.rerun()
    with delete_col:
        if st.button(
            "Yes, delete",
            key=f"confirm_delete_{request_id}",
            type="primary",
            use_container_width=True,
        ):
            if delete_registration_request(request_id, row_number=row_number):
                st.session_state["admin_action_notice"] = (
                    f"Deleted request {request_id}."
                )
                st.rerun()
            else:
                st.error("Could not delete this request. Refresh and try again.")


@st.dialog("Approve request", width="small")
def _registration_approve_dialog(
    row: dict[str, object], receipt_value: str, request_id: str, name: str
) -> None:
    """Confirm approval (with optional WhatsApp payment check) in a popup."""
    request_user_type = clean_text(row.get("user_type"))
    is_doctor = request_user_type.casefold() == "doctor"
    is_clinic = is_clinic_user_type(request_user_type)
    if is_clinic:
        clinic = clean_text(row.get("clinic_name")) or "this clinic"
        st.markdown(f"Create the clinic login for **{clinic}**?")
        st.caption(
            f"Request `{request_id}` - owner {name} - "
            f"{clean_text(row.get('clinic_type')) or 'clinic'}. A Clinic ID "
            "(starts with C-), username and temporary password are generated "
            "automatically. Confirm registration/payment terms (Rs. 14,000 / 100 patient slots; Rs. 28,000 services unlock after registration) before approving."
        )
    elif is_doctor:
        st.markdown(f"Create the doctor account for **{name}**?")
        st.caption(
            f"Request `{request_id}` - PMDC "
            f"{clean_text(row.get('pmdc_no')) or 'not provided'}. A Doctor ID, "
            "username and temporary password are generated automatically."
        )
    else:
        st.markdown(f"Create the patient account for **{name}**?")
        st.caption(
            f"Request `{request_id}`. A Patient ID, username and temporary password "
            "are generated automatically and the request moves to Patient Records."
        )
    whatsapp_verified = False
    whatsapp_ref = ""
    if not receipt_value and not is_doctor and not is_clinic:
        whatsapp_verified = st.checkbox(
            "Payment verified on WhatsApp",
            key=f"dlg_wa_verified_{request_id}",
        )
        whatsapp_ref = st.text_input(
            "Transaction reference (optional)",
            key=f"dlg_wa_ref_{request_id}",
        )
    cancel_col, approve_col = st.columns(2)
    with cancel_col:
        if st.button(
            "Cancel",
            key=f"dlg_cancel_approve_{request_id}",
            use_container_width=True,
        ):
            st.rerun()
    with approve_col:
        if st.button(
            "Approve",
            key=f"dlg_confirm_approve_{request_id}",
            type="primary",
            use_container_width=True,
        ):
            try:
                approval = _approve_one_registration_request(
                    row,
                    receipt_value,
                    whatsapp_verified,
                    whatsapp_ref,
                )
            except ValueError as error:
                st.warning(str(error))
            except Exception as error:
                if _is_sheet_quota_error(error):
                    st.warning(
                        "Google Sheets is temporarily rate-limited (quota exceeded). "
                        "Please wait about a minute, then click Approve again. "
                        "If the account was already created, check Patient, Doctor "
                        "or Clinic records before retrying."
                    )
                else:
                    st.error(f"Request {request_id} could not be approved.")
                with st.expander("Technical error"):
                    st.code(str(error))
            else:
                st.session_state["admin_action_notice"] = approval
                st.rerun()


@st.dialog("Edit request", width="large")
def _registration_edit_dialog(
    card_key: str,
    row: dict[str, object],
    request_id: str,
    row_number: int,
    name: str,
) -> None:
    """Edit the submitted details before the request is approved."""
    st.caption(f"{name} · `{request_id}`")
    notes_value = clean_text(row.get("notes"))
    if notes_value:
        st.caption(f"Patient note: {notes_value}")
    request_user_type = clean_text(row.get("user_type"))
    is_clinic = is_clinic_user_type(request_user_type)

    gender_options = [
        "Male",
        "Female",
        "Other",
        "Prefer not to say",
    ]
    current_gender = clean_text(row.get("gender"))
    if current_gender and current_gender not in gender_options:
        gender_options.append(current_gender)
    blood_options = [
        "Unknown",
        "A+",
        "A-",
        "B+",
        "B-",
        "AB+",
        "AB-",
        "O+",
        "O-",
    ]
    current_blood = clean_text(row.get("blood_group"))
    if current_blood and current_blood not in blood_options:
        blood_options.append(current_blood)

    with st.form(f"edit_reg_request_{card_key}"):
        edit_left, edit_right = st.columns(2)
        with edit_left:
            edit_name = st.text_input(
                "Full name",
                value=clean_text(row.get("full_name")),
                key=f"edit_name_{card_key}",
            )
            edit_cnic = st.text_input(
                "CNIC",
                value=clean_text(row.get("cnic")),
                key=f"edit_cnic_{card_key}",
            )
            edit_phone = st.text_input(
                "Phone / WhatsApp",
                value=clean_text(row.get("phone")),
                key=f"edit_phone_{card_key}",
            )
            edit_email = st.text_input(
                "Email",
                value=clean_text(row.get("email")),
                key=f"edit_email_{card_key}",
            )
            edit_username = st.text_input(
                "Preferred username",
                value=clean_text(row.get("preferred_username")),
                key=f"edit_username_{card_key}",
            )
        with edit_right:
            edit_dob = st.text_input(
                "Date of birth (YYYY-MM-DD)",
                value=clean_text(row.get("date_of_birth")),
                key=f"edit_dob_{card_key}",
            )
            edit_age = st.text_input(
                "Age",
                value=clean_text(row.get("age")),
                key=f"edit_age_{card_key}",
            )
            edit_gender = st.selectbox(
                "Gender",
                gender_options,
                index=gender_options.index(current_gender)
                if current_gender in gender_options
                else 0,
                key=f"edit_gender_{card_key}",
            )
            edit_blood = st.selectbox(
                "Blood group",
                blood_options,
                index=blood_options.index(current_blood)
                if current_blood in blood_options
                else 0,
                key=f"edit_blood_{card_key}",
            )
            edit_address = st.text_input(
                "Address / city",
                value=clean_text(row.get("address")),
                key=f"edit_address_{card_key}",
            )
            edit_pmdc = ""
            if request_user_type.casefold() == "doctor":
                edit_pmdc = st.text_input(
                    "PMDC No.",
                    value=clean_text(row.get("pmdc_no")),
                    key=f"edit_pmdc_{card_key}",
                )

        edit_clinic_name = ""
        edit_clinic_type = ""
        edit_clinic_reg_no = ""
        edit_clinic_services = ""
        edit_clinic_doctors_count = ""
        if is_clinic:
            st.markdown(
                '<div class="reg-section">Clinic information</div>',
                unsafe_allow_html=True,
            )
            edit_clinic_name = st.text_input(
                "Clinic name",
                value=clean_text(row.get("clinic_name")),
                key=f"edit_clinic_name_{card_key}",
            )
            clinic_type_options = list(CLINIC_TYPE_OPTIONS)
            current_clinic_type = clean_text(row.get("clinic_type"))
            if current_clinic_type and current_clinic_type not in clinic_type_options:
                clinic_type_options.append(current_clinic_type)
            edit_clinic_type = st.selectbox(
                "Clinic type",
                clinic_type_options,
                index=clinic_type_options.index(current_clinic_type)
                if current_clinic_type in clinic_type_options
                else 0,
                key=f"edit_clinic_type_{card_key}",
            )
            edit_clinic_reg_no = st.text_input(
                "Registration / licence no.",
                value=clean_text(row.get("clinic_registration_no")),
                key=f"edit_clinic_reg_no_{card_key}",
            )
            edit_clinic_services = st.text_input(
                "Services",
                value=clean_text(row.get("clinic_services")),
                key=f"edit_clinic_services_{card_key}",
            )
            edit_clinic_doctors_count = st.text_input(
                "Number of doctors",
                value=clean_text(row.get("clinic_doctors_count")),
                key=f"edit_clinic_doctors_count_{card_key}",
            )

        edit_em_left, edit_em_right = st.columns(2)
        with edit_em_left:
            edit_emergency_name = st.text_input(
                "Emergency contact name",
                value=clean_text(row.get("emergency_contact_name")),
                key=f"edit_emergency_name_{card_key}",
            )
        with edit_em_right:
            edit_emergency_phone = st.text_input(
                "Emergency contact number",
                value=clean_text(row.get("emergency_contact_phone")),
                key=f"edit_emergency_phone_{card_key}",
            )

        edit_saved = st.form_submit_button(
            "💾 Save changes",
            use_container_width=True,
            type="primary",
        )

    if edit_saved:
        if not edit_name.strip() or not edit_phone.strip():
            st.warning("Full name and phone are required.")
        elif is_clinic and not all(
            [
                edit_clinic_name.strip(),
                edit_clinic_reg_no.strip(),
                edit_clinic_services.strip(),
                edit_clinic_doctors_count.strip(),
            ]
        ):
            st.warning("Clinic name, registration number, services and doctor count are required.")
        elif edit_email.strip() and not valid_email(edit_email):
            st.warning("Enter a valid email address.")
        else:
            normalized_edit_username = normalize_username(edit_username)
            if edit_username.strip() and not re.fullmatch(
                r"[a-z0-9_.-]{3,30}", normalized_edit_username
            ):
                st.warning(
                    "Username must be 3-30 characters "
                    "(letters, numbers, _, . or -)."
                )
            elif update_registration_request(
                request_id,
                row_number=row_number,
                full_name=edit_name.strip(),
                cnic=edit_cnic.strip(),
                phone=edit_phone.strip(),
                email=edit_email.strip(),
                date_of_birth=edit_dob.strip(),
                age=edit_age.strip(),
                gender=edit_gender,
                blood_group=edit_blood,
                address=edit_address.strip(),
                emergency_contact_name=edit_emergency_name.strip(),
                emergency_contact_phone=edit_emergency_phone.strip(),
                preferred_username=normalized_edit_username,
                pmdc_no=normalize_pmdc(edit_pmdc),
                clinic_name=edit_clinic_name.strip(),
                owner_name=edit_name.strip() if is_clinic else "",
                clinic_registration_no=edit_clinic_reg_no.strip(),
                clinic_type=edit_clinic_type.strip(),
                clinic_services=edit_clinic_services.strip(),
                clinic_doctors_count=edit_clinic_doctors_count.strip(),
            ):
                st.session_state["admin_action_notice"] = (
                    f"Updated request {request_id}."
                )
                st.rerun()
            else:
                st.error(
                    "Could not save the changes. Check Google Sheets "
                    "access and try again."
                )


def _render_registration_table_row(row: dict[str, object]) -> None:
    """One request as a row of the table, ending with its action buttons."""
    request_id = clean_text(row["request_id"])
    row_number = int(row.get("row") or 0)
    card_key = (
        "reg_"
        + str(row_number)
        + "_"
        + re.sub(r"[^a-z0-9]+", "_", request_id.casefold()).strip("_")
    )
    name = clean_text(row.get("full_name")) or "Unnamed requester"
    created = clean_text(row.get("created_at")) or "N/A"
    request_user_type = clean_text(row.get("user_type"))
    is_doctor = request_user_type.casefold() == "doctor"
    is_clinic = is_clinic_user_type(request_user_type)
    pmdc = clean_text(row.get("pmdc_no"))
    clinic_name_value = clean_text(row.get("clinic_name"))
    clinic_registration_no = clean_text(row.get("clinic_registration_no"))
    clinic_doctors_count = clean_text(row.get("clinic_doctors_count"))
    receipt_value = clean_text(row.get("receipt_file"))
    receipt_path = BASE_DIR / receipt_value if receipt_value else None
    receipt_ready = bool(receipt_path and receipt_path.is_file())

    age = clean_text(row.get("age"))
    birth_extra = " · ".join(
        bit
        for bit in (
            f"{age} yrs" if age else "",
            clean_text(row.get("gender")),
        )
        if bit
    )
    emergency = " / ".join(
        bit
        for bit in (
            clean_text(row.get("emergency_contact_name")),
            clean_text(row.get("emergency_contact_phone")),
        )
        if bit
    )

    def value(key: str) -> str:
        return html.escape(clean_text(row.get(key)) or "—")

    with st.container(key=f"req_row_{card_key}"):
        cells = st.columns(_REGISTRATION_COLUMN_WEIGHTS, vertical_alignment="center")

        with cells[0]:
            if is_clinic:
                requester_pill = '<span class="req-pill req-pill-clinic">CLINIC</span>'
            elif is_doctor:
                requester_pill = '<span class="req-pill req-pill-doc">DOCTOR</span>'
            else:
                requester_pill = '<span class="req-pill">PENDING</span>'
            requester_sub = f"{html.escape(request_id)} | {html.escape(created)}"
            if is_clinic:
                if clinic_name_value:
                    requester_sub += f" | {html.escape(clinic_name_value)}"
                if clinic_registration_no:
                    requester_sub += f" | Reg {html.escape(clinic_registration_no)}"
            elif is_doctor and pmdc:
                requester_sub += f" | PMDC {html.escape(pmdc)}"
            st.markdown(
                _table_cell(
                    "Requester",
                    f'<span class="req-name">{html.escape(name)}</span> '
                    f"{requester_pill}",
                    requester_sub,
                ),
                unsafe_allow_html=True,
            )
        with cells[1]:
            st.markdown(
                _table_cell("Contact", f"<b>{value('phone')}</b>", value("email")),
                unsafe_allow_html=True,
            )
        with cells[2]:
            st.markdown(_table_cell("CNIC", value("cnic")), unsafe_allow_html=True)
        with cells[3]:
            if is_clinic:
                st.markdown(
                    _table_cell(
                        "Clinic type",
                        value("clinic_type"),
                        html.escape(
                            f"{clinic_doctors_count} doctors" if clinic_doctors_count else "-"
                        ),
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    _table_cell("Birth", value("date_of_birth"), html.escape(birth_extra or "-")),
                    unsafe_allow_html=True,
                )
        with cells[4]:
            if is_clinic:
                st.markdown(
                    _table_cell("Services", value("clinic_services")),
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    _table_cell("Blood", value("blood_group")), unsafe_allow_html=True
                )
        with cells[5]:
            if is_clinic and clinic_name_value:
                address_sub = "Clinic: " + html.escape(clinic_name_value)
            elif emergency:
                address_sub = html.escape(emergency)
            else:
                address_sub = "-"
            st.markdown(
                _table_cell("Address", value("address"), address_sub),
                unsafe_allow_html=True,
            )
        with cells[6]:
            st.markdown(
                _table_cell("Username", value("preferred_username")),
                unsafe_allow_html=True,
            )
        with cells[7]:
            if st.button(
                "✅ Approve",
                key=f"approve_request_{card_key}",
                type="primary",
                use_container_width=True,
            ):
                _registration_approve_dialog(row, receipt_value, request_id, name)
            utility_actions = ["Receipt", "Edit"] if receipt_ready else ["Edit"]
            utility_actions.append("Delete")
            utility_columns = st.columns(len(utility_actions))
            for action, column in zip(utility_actions, utility_columns):
                with column:
                    if action == "Receipt":
                        if st.button(
                            "Receipt",
                            key=f"view_receipt_{card_key}",
                            use_container_width=True,
                        ):
                            _registration_receipt_dialog(
                                str(receipt_path),
                                f"{name} · {request_id}",
                                card_key,
                            )
                    elif action == "Edit":
                        if st.button(
                            "Edit",
                            key=f"edit_request_{card_key}",
                            use_container_width=True,
                        ):
                            _registration_edit_dialog(
                                card_key, row, request_id, row_number, name
                            )
                    else:
                        with st.container(key=f"req_del_{card_key}"):
                            if st.button(
                                "Delete",
                                key=f"delete_request_{card_key}",
                                use_container_width=True,
                                help="Delete this request",
                            ):
                                _registration_delete_dialog(
                                    request_id, row_number, name
                                )




def _render_registration_requests_tab() -> None:
    """Review, correct and approve patient, doctor and clinic requests."""
    st.markdown(_REQUEST_TABLES_CSS, unsafe_allow_html=True)
    st.subheader("Registration Requests")
    st.caption(
        "New patient, doctor and clinic sign-ups wait here. Verify payment for "
        "patients, PMDC for doctors, or clinic registration and owner CNIC for "
        "clinics. Approval creates the login and sends it on WhatsApp."
    )

    requests = list_registration_requests()
    if not requests:
        st.info("No registration requests have been submitted yet.")
        return

    pending = [
        row
        for row in requests
        if clean_text(row.get("status")).casefold() not in {"approved", "rejected"}
    ]
    approved_count = sum(
        1
        for row in requests
        if clean_text(row.get("status")).casefold() == "approved"
    )
    rejected_count = sum(
        1
        for row in requests
        if clean_text(row.get("status")).casefold() == "rejected"
    )
    count_line = f"**{len(pending)}** pending"
    if approved_count:
        count_line += f" · {approved_count} approved"
    if rejected_count:
        count_line += f" · {rejected_count} rejected"
    st.caption(count_line)

    if not pending:
        st.success("No pending requests. Approved accounts are ready for login.")
        return

    # Newest submissions first.
    pending.sort(key=lambda row: clean_text(row.get("created_at")), reverse=True)

    with st.container(key="req_table_reg"):
        _request_table_header("reg", _REGISTRATION_COLUMNS)
        for row in pending:
            _render_registration_table_row(row)


# ---------------------------------------------------------
# Signed clinics, patient check-in and the PMDC doctor portal
# ---------------------------------------------------------
def _signed_clinic_card(clinic: dict[str, object], key_prefix: str, for_doctor: bool) -> None:
    """Render a solid white clinic card (no transparent container)."""
    st.markdown(
        f"""
        <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:14px;
                    padding:16px; box-shadow:0 6px 18px rgba(15,23,42,0.06);">
          <div style="font-size:1.02rem;font-weight:800;color:#0f172a;">{clinic['name']}</div>
          <div style="font-size:0.7rem;font-weight:800;color:#047857;letter-spacing:.05em;">
            ✓ SIGNED CLINIC
          </div>
          <div style="font-size:0.78rem;color:#475569;line-height:1.5;margin-top:8px;">
            {clinic['description']}
          </div>
          <div style="font-size:0.78rem;color:#475569;line-height:1.5;margin-top:8px;">
            <b>Services:</b> {clinic['services']}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    user = st.session_state.get("current_user", {}) or {}
    if not for_doctor and clean_text(user.get("user_type")).casefold() != "patient":
        return

    joined = [
        part.strip().casefold()
        for part in clean_text(user.get("clinic_id")).split(",")
        if part.strip()
    ]
    clinic_id = str(clinic["id"])
    user_id = clean_text(user.get("user_id"))
    user_name = clean_text(user.get("full_name"))

    if clinic_id.casefold() in joined:
        st.success("You are linked to this clinic")
        return

    if for_doctor:
        pending = [
            row for row in list_doctor_clinic_requests()
            if clean_text(row["doctor_id"]).casefold() == user_id.casefold()
            and clean_text(row["clinic_id"]).casefold() == clinic_id.casefold()
            and clean_text(row["status"]).casefold() == "pending"
        ]
    else:
        pending = [
            row for row in list_patient_clinic_requests()
            if clean_text(row["patient_id"]).casefold() == user_id.casefold()
            and clean_text(row["clinic_id"]).casefold() == clinic_id.casefold()
            and clean_text(row["status"]).casefold() == "pending"
        ]

    if pending:
        st.info("Join request pending admin approval")
        return

    if st.button(
        f"Join {clinic['short_name']}",
        key=f"{key_prefix}_join_{clinic_id}",
        use_container_width=True,
    ):
        try:
            if for_doctor:
                request_id = create_doctor_clinic_request(
                    user_id,
                    user_name,
                    clean_text(user.get("pmdc_no")),
                    clinic_id,
                )
            else:
                request_id = create_patient_clinic_request(
                    user_id,
                    user_name,
                    clinic_id,
                )
            st.success(f"Join request sent ({request_id}).")
            st.rerun()
        except Exception as error:
            st.error(f"Could not send request: {error}")


def _render_signed_clinics_panel(for_doctor: bool = False, key_prefix: str = "signed") -> None:
    st.subheader("Signed Clinics")
    st.caption(
        "IHS Smart Clinic is linked automatically. Join Smile or PHC below; "
        "the admin approves the request before the clinic is linked."
    )
    columns = st.columns(len(CLINICS))
    for column, clinic in zip(columns, CLINICS):
        with column:
            _signed_clinic_card(clinic, key_prefix, for_doctor)


def _render_clinic_checkin_panel(user: dict[str, str]) -> None:
    st.subheader("Clinic Check-in")
    st.caption(
        "Check in at any signed clinic. IHS, Smile Clinic (in-patient, home care, "
        "clinical drives) and PHC Clinic (in-patient) are available."
    )
    with st.form("clinic_checkin_form", clear_on_submit=True):
        check_cols = st.columns(2)
        with check_cols[0]:
            clinic_label = st.selectbox(
                "Check in at",
                clinic_choice_labels(),
                index=clinic_choice_index(user),
                key="checkin_clinic",
            )
        with check_cols[1]:
            visit_type = st.selectbox(
                "Visit type",
                [
                    "General OPD",
                    "In-Patient",
                    "Home Care",
                    "Clinical Drive / Organization",
                ],
                key="checkin_visit_type",
            )
        phone = st.text_input("Contact phone (optional)", key="checkin_phone")
        notes = st.text_area("Notes (optional)", key="checkin_notes", height=70)
        submit = st.form_submit_button("✓ Check in", use_container_width=True)

    if submit:
        clinic_id = clinic_id_from_label(clinic_label)
        try:
            checkin_id = record_patient_checkin(
                user.get("user_id", ""),
                user.get("full_name", ""),
                clinic_id,
                visit_type,
                phone,
                notes,
            )
            st.success(f"Checked in at {clinic_name(clinic_id)}. Reference: {checkin_id}")
            st.rerun()
        except Exception as error:
            st.error(f"Check-in could not be saved: {error}")

    recent = list_patient_checkins(user.get("user_id", ""))
    if recent:
        with st.expander(f"My check-ins ({len(recent)})", expanded=False):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Reference": row["checkin_id"],
                            "Clinic": row["clinic_name"],
                            "Visit type": row["visit_type"],
                            "Checked in": row["checked_in_at"],
                            "Notes": row["notes"],
                        }
                        for row in reversed(recent)
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )


def _render_doctor_portal_login() -> None:
    st.markdown("## Doctor sign in")
    st.caption(
        "Use your **PMDC No. as both User ID and password**, or your account password. "
        "Doctor accounts are issued by the IHS administrator."
    )
    with st.form("doctor_portal_login_form", clear_on_submit=False):
        pmdc = st.text_input("PMDC No.", placeholder="Enter your PMDC registration number")
        password = st.text_input("Password", type="password", placeholder="Same as PMDC No.")
        submitted = st.form_submit_button("Log in to Doctors Portal", use_container_width=True)

    if submitted:
        if not pmdc.strip() or not password:
            st.warning("Enter your PMDC No. and password.")
            return
        user = find_user_by_pmdc(pmdc)
        if not user:
            st.error(
                "No doctor account found for this PMDC No. "
                "Please ask the IHS admin to create your account."
            )
            return
        if clean_text(user.get("user_type", "")).casefold() != "doctor":
            st.error("This PMDC No. is not linked to a doctor account.")
            return
        password_ok = password_matches(
            password, user.get("password_hash", ""), user.get("password_salt", "")
        ) or normalize_pmdc(password) == normalize_pmdc(pmdc)
        if not password_ok:
            st.error(
                "Incorrect password. Use your PMDC No. as the password, "
                "or the password issued by the admin."
            )
            return
        save_login_session(user)
        update_last_login(user.get("user_id", ""))
        st.session_state.active_page = "dashboard"
        st.rerun()

    st.markdown(
        "<div style='margin-top:1rem;font-size:0.85rem;'>"
        "<a href='/?view=app'>Patient / admin sign in →</a></div>",
        unsafe_allow_html=True,
    )


def doctor_display_name(name: str) -> str:
    """Avoid rendering 'Dr. Dr. X' when a stored doctor name already has the title."""
    cleaned = clean_text(name) or "Doctor"
    return cleaned if cleaned.casefold().startswith("dr.") else f"Dr. {cleaned}"


def doctor_portal_page() -> None:
    """Standalone doctors portal served at /doctors (?view=doctors locally)."""
    st.markdown(flip_logo_html(112), unsafe_allow_html=True)
    st.markdown(
        "<h1 class='login-title'>IHS × Sehat Plus; Doctors Portal</h1>",
        unsafe_allow_html=True,
    )
    user = st.session_state.get("current_user", {}) or {}
    if not st.session_state.get("logged_in") or clean_text(
        user.get("user_type", "")
    ).casefold() != "doctor":
        _render_doctor_portal_login()
        return

    if st.session_state.active_page == "doctor_my_bookings":
        doctor_my_bookings_page()
        if st.button("← Back to Doctor Portal", use_container_width=True):
            st.session_state.active_page = "dashboard"
            st.rerun()
        return

    top_navigation("")
    st.success(
        f"{doctor_display_name(user.get('full_name', 'Doctor'))} · "
        f"PMDC {user.get('pmdc_no') or 'not set'} · "
        f"{user.get('user_id', '')}"
    )

    _render_signed_clinics_panel(for_doctor=True, key_prefix="doctor")

    st.markdown("---")
    st.subheader("My Clinics")
    joined_ids = [
        part.strip()
        for part in clean_text(user.get("clinic_id", "")).split(",")
        if part.strip()
    ]
    if joined_ids:
        st.markdown(
            " · ".join(f"**{clinic_name(clinic_id)}**" for clinic_id in joined_ids)
        )
    else:
        st.info("No clinic linked yet. Send a join request above.")

    mine = [
        row for row in list_doctor_clinic_requests()
        if clean_text(row["doctor_id"]).casefold()
        == clean_text(user.get("user_id", "")).casefold()
    ]
    if mine:
        with st.expander(f"My join requests ({len(mine)})", expanded=False):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Reference": row["request_id"],
                            "Clinic": row["clinic_name"],
                            "Status": row["status"].title(),
                            "Requested": row["created_at"],
                        }
                        for row in reversed(mine)
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )

    st.markdown("---")
    if st.button("📅 My Bookings", use_container_width=True):
        st.session_state.active_page = "doctor_my_bookings"
        st.rerun()


def _render_clinic_accounts_tab() -> None:
    """Admin view of approved clinic accounts."""
    st.subheader("Clinic Accounts")
    st.caption(
        "Clinics approved from Registration Requests appear here. Click a clinic to view, "
        "edit, or delete the account. Clinics sign in from the main login page using their "
        "username/email and password."
    )

    clinics = [
        user for user in get_all_users()
        if is_clinic_user_type(user.get("user_type", ""))
    ]
    st.markdown(f"**Clinic accounts ({len(clinics)})**")
    if not clinics:
        st.info("No clinic accounts yet. Approve a clinic signup request to create one.")
        return

    st.caption("Click a clinic to see login details (including temporary password), edit the account, or delete it.")
    for user in clinics:
        clinic_id = clean_text(user.get("user_id"))
        clinic_label = clean_text(user.get("clinic_name")) or clean_text(user.get("full_name")) or "Clinic"
        with st.container(border=True):
            name_col, open_col = st.columns([6, 1.2])
            with name_col:
                st.markdown(
                    '<div class="ihs-doctor-card" style="background:#ffffff;border-radius:10px;padding:6px 8px;">'
                    f'<div style="font-size:0.95rem;font-weight:700;color:#0f172a;">'
                    f"{html.escape(clinic_label)}"
                    f' <code style="color:#047857;font-size:0.82rem;">{html.escape(clinic_id)}</code>'
                    f' &middot; {html.escape(clean_text(user.get("clinic_type")) or "Clinic")}</div>'
                    f'<div style="font-size:0.76rem;color:#64748b;margin-top:3px;">'
                    f"Owner: {html.escape(clean_text(user.get('owner_name')) or clean_text(user.get('full_name')) or 'N/A')} &middot; "
                    f"Phone: {html.escape(clean_text(user.get('contact_info')) or 'N/A')} &middot; "
                    f"Email: {html.escape(clean_text(user.get('email')) or 'N/A')}<br/>"
                    f"Reg/Licence: {html.escape(clean_text(user.get('clinic_registration_no')) or 'N/A')} &middot; "
                    f"Doctors: {html.escape(clean_text(user.get('clinic_doctors_count')) or 'N/A')} &middot; "
                    f"Services: {html.escape(clean_text(user.get('clinic_services')) or 'N/A')}</div>"
                    "</div>",
                    unsafe_allow_html=True,
                )
            with open_col:
                clinic_key = re.sub(r"[^a-z0-9]+", "_", clinic_id.casefold()).strip("_") or "clinic"
                if st.button("Open details", key=f"open_clinic_{clinic_key}", use_container_width=True):
                    st.session_state["account_detail_user_id"] = clinic_id
                    st.rerun()


def _render_doctor_accounts_tab() -> None:
    st.subheader("Doctor Accounts (PMDC login)")
    st.caption(
        "Doctors approved from Registration Requests appear here with their Doctor ID, "
        "username and temporary password. Click a doctor to view, edit or delete the account. "
        "Doctors sign in at /doctors (locally: /?view=doctors)."
    )

    with st.form("admin_create_doctor_form", clear_on_submit=True):
        doctor_cols = st.columns(2)
        with doctor_cols[0]:
            doctor_name = st.text_input("Doctor full name", placeholder="Dr. Full Name")
        with doctor_cols[1]:
            pmdc_no = st.text_input("PMDC No.", placeholder="e.g. 12345")
        with doctor_cols[0]:
            doctor_email = st.text_input("Email (optional)")
        create_doctor = st.form_submit_button("Create doctor account", use_container_width=True)

    if create_doctor:
        normalized_pmdc = normalize_pmdc(pmdc_no)
        if not doctor_name.strip() or not normalized_pmdc:
            st.warning("Doctor name and PMDC No. are required.")
        elif find_user_by_pmdc(normalized_pmdc):
            st.error("A doctor account already exists for this PMDC No.")
        else:
            try:
                email = doctor_email.strip() or f"{normalized_pmdc}@ihs-doctor.local"
                created = create_user(
                    full_name=doctor_name,
                    email=email,
                    username=normalized_pmdc,
                    password=normalized_pmdc,
                    user_type="Doctor",
                    gender="",
                )
                update_user_fields(
                    created["user_id"],
                    {
                        "pmdc_no": normalized_pmdc,
                        "clinic_id": DEFAULT_CLINIC_ID,
                    },
                )
                st.session_state["admin_action_notice"] = (
                    f"Doctor account created. User ID: **{created['user_id']}** · "
                    f"PMDC / password: **{normalized_pmdc}**"
                )
                st.rerun()
            except Exception as error:
                st.error(f"Could not create doctor account: {error}")

    doctors = [
        user for user in get_all_users()
        if clean_text(user.get("user_type", "")).casefold() == "doctor"
    ]
    st.markdown(f"**Doctor accounts ({len(doctors)})**")
    if doctors:
        st.caption(
            "Click a doctor to see the login details (including the temporary password), "
            "edit the account, or delete it."
        )
        for user in doctors:
            doctor_id = clean_text(user.get("user_id"))
            with st.container(border=True):
                name_col, open_col = st.columns([6, 1.2])
                with name_col:
                    st.markdown(
                        '<div class="ihs-doctor-card" style="background:#ffffff;border-radius:10px;padding:6px 8px;">'
                        f'<div style="font-size:0.95rem;font-weight:700;color:#0f172a;">'
                        f"{html.escape(clean_text(user.get('full_name')) or 'Doctor')}"
                        f' <code style="color:#4338ca;font-size:0.82rem;">{html.escape(doctor_id)}</code>'
                        f' &middot; PMDC {html.escape(clean_text(user.get("pmdc_no")) or "N/A")}</div>'
                        f'<div style="font-size:0.76rem;color:#64748b;margin-top:3px;">'
                        f"Specialty: {html.escape(clean_text(user.get('specialty')) or 'N/A')} &middot; "
                        f"Email: {html.escape(clean_text(user.get('email')) or 'N/A')}</div>"
                        "</div>",
                        unsafe_allow_html=True,
                    )
                with open_col:
                    doc_key = re.sub(r"[^a-z0-9]+", "_", doctor_id.casefold()).strip("_")
                    if st.button("Open details", key=f"open_doctor_{doc_key}", use_container_width=True):
                        st.session_state["account_detail_user_id"] = doctor_id
                        st.rerun()
    else:
        st.info("No doctor accounts yet.")


_DOCTOR_CLINIC_COLUMNS: list[tuple[str, float]] = [
    ("Doctor", 1.7),
    ("PMDC", 1.0),
    ("Clinic", 1.7),
    ("Requested", 1.3),
    ("Status", 0.8),
    ("Action", 1.5),
]


def _render_doctor_clinic_request_row(row: dict[str, str]) -> None:
    """One doctor clinic join request as a table row."""
    request_id = clean_text(row.get("request_id"))
    row_key = (
        re.sub(r"[^a-z0-9]+", "_", request_id.casefold()).strip("_")
        or f"row_{row.get('row')}"
    )
    status = clean_text(row.get("status"))
    pending = status.casefold() == "pending"
    doctor_label = clean_text(row.get("doctor_name")) or clean_text(row.get("doctor_id"))

    with st.container(key=f"req_row_dcr_{row_key}"):
        cells = st.columns(
            [weight for _, weight in _DOCTOR_CLINIC_COLUMNS],
            vertical_alignment="center",
        )
        with cells[0]:
            st.markdown(
                _table_cell(
                    "Doctor",
                    f'<span class="req-name">{html.escape(doctor_label)}</span>',
                    html.escape(clean_text(row.get("doctor_id"))),
                ),
                unsafe_allow_html=True,
            )
        with cells[1]:
            st.markdown(
                _table_cell("PMDC", html.escape(clean_text(row.get("pmdc_no")) or "N/A")),
                unsafe_allow_html=True,
            )
        with cells[2]:
            st.markdown(
                _table_cell(
                    "Clinic",
                    f"<b>{html.escape(clean_text(row.get('clinic_name')) or 'Unknown clinic')}</b>",
                    html.escape(clean_text(row.get("clinic_id"))),
                ),
                unsafe_allow_html=True,
            )
        with cells[3]:
            st.markdown(
                _table_cell(
                    "Requested",
                    f"{html.escape(clean_text(row.get('created_at')) or 'N/A')}<br>"
                    f"{html.escape(request_id)}",
                ),
                unsafe_allow_html=True,
            )
        with cells[4]:
            st.markdown(
                _table_cell("Status", _status_pill(status)),
                unsafe_allow_html=True,
            )
        with cells[5]:
            if not pending:
                st.markdown(
                    _table_cell("Action", f"Status: {html.escape(status.title())}"),
                    unsafe_allow_html=True,
                )
            else:
                approve_col, reject_col = st.columns(2)
                with approve_col:
                    if st.button(
                        "✅ Approve",
                        key=f"dcr_approve_{request_id}",
                        type="primary",
                        use_container_width=True,
                    ):
                        user = find_user_by_id(row["doctor_id"])
                        if not user:
                            st.error(
                                f"Doctor account {row['doctor_id']} was not found. "
                                "No clinic was linked."
                            )
                        else:
                            linked = link_clinic_to_user(
                                row["doctor_id"],
                                clean_text(row["clinic_id"]),
                            )
                            approved = update_doctor_clinic_request(
                                request_id,
                                row_number=int(row["row"]),
                                status="approved",
                            )
                            if linked and approved:
                                st.session_state["admin_action_notice"] = (
                                    f"Approved only request **{request_id}**. "
                                    f"{doctor_label} is now "
                                    f"linked to {row['clinic_name']}."
                                )
                            else:
                                st.session_state["admin_action_notice"] = (
                                    f"Request {request_id} was only partially "
                                    "updated. Check the doctor account and retry."
                                )
                            st.rerun()
                with reject_col:
                    if st.button(
                        "✕ Reject",
                        key=f"dcr_reject_{request_id}",
                        use_container_width=True,
                    ):
                        rejected = update_doctor_clinic_request(
                            request_id,
                            row_number=int(row["row"]),
                            status="rejected",
                        )
                        st.session_state["admin_action_notice"] = (
                            f"Rejected only request **{request_id}**."
                            if rejected
                            else f"Request {request_id} could not be rejected."
                        )
                        st.rerun()


def _render_doctor_clinic_requests_tab() -> None:
    st.markdown(_REQUEST_TABLES_CSS, unsafe_allow_html=True)
    st.subheader("Doctor Clinic Join Requests")
    st.caption(
        "Approve links the requested clinic to the doctor's account. "
        "IHS Smart Clinic stays as the primary link."
    )
    rows = list_doctor_clinic_requests()
    if not rows:
        st.info("No doctor clinic requests yet.")
        return
    rows.sort(key=lambda row: row.get("created_at", ""), reverse=True)
    # Pending requests on top; handled ones stay below in newest-first order.
    rows.sort(key=lambda row: clean_text(row.get("status")).casefold() != "pending")
    with st.container(key="req_table_dcr"):
        _request_table_header("dcr", _DOCTOR_CLINIC_COLUMNS)
        for row in rows:
            _render_doctor_clinic_request_row(row)


_PATIENT_CLINIC_COLUMNS: list[tuple[str, float]] = [
    ("Patient", 1.8),
    ("Patient ID", 1.1),
    ("Clinic", 1.8),
    ("Requested", 1.3),
    ("Status", 0.8),
    ("Action", 1.5),
]


def _render_patient_clinic_request_row(row: dict[str, str]) -> None:
    """One patient clinic join request as a table row."""
    request_id = clean_text(row.get("request_id"))
    row_key = (
        re.sub(r"[^a-z0-9]+", "_", request_id.casefold()).strip("_")
        or f"row_{row.get('row')}"
    )
    status = clean_text(row.get("status"))
    pending = status.casefold() == "pending"
    patient_label = clean_text(row.get("patient_name")) or clean_text(row.get("patient_id"))

    with st.container(key=f"req_row_pcr_{row_key}"):
        cells = st.columns(
            [weight for _, weight in _PATIENT_CLINIC_COLUMNS],
            vertical_alignment="center",
        )
        with cells[0]:
            st.markdown(
                _table_cell(
                    "Patient",
                    f'<span class="req-name">{html.escape(patient_label)}</span>',
                    html.escape(request_id),
                ),
                unsafe_allow_html=True,
            )
        with cells[1]:
            st.markdown(
                _table_cell("Patient ID", html.escape(clean_text(row.get("patient_id")))),
                unsafe_allow_html=True,
            )
        with cells[2]:
            st.markdown(
                _table_cell(
                    "Clinic",
                    f"<b>{html.escape(clean_text(row.get('clinic_name')) or 'Unknown clinic')}</b>",
                    html.escape(clean_text(row.get("clinic_id"))),
                ),
                unsafe_allow_html=True,
            )
        with cells[3]:
            st.markdown(
                _table_cell(
                    "Requested",
                    html.escape(clean_text(row.get("created_at")) or "N/A"),
                ),
                unsafe_allow_html=True,
            )
        with cells[4]:
            st.markdown(
                _table_cell("Status", _status_pill(status)),
                unsafe_allow_html=True,
            )
        with cells[5]:
            if not pending:
                st.markdown(
                    _table_cell("Action", f"Status: {html.escape(status.title())}"),
                    unsafe_allow_html=True,
                )
            else:
                approve_col, reject_col = st.columns(2)
                with approve_col:
                    if st.button(
                        "✅ Approve",
                        key=f"pcr_approve_{request_id}",
                        type="primary",
                        use_container_width=True,
                    ):
                        user = find_user_by_id(row["patient_id"])
                        if not user:
                            st.error(
                                f"Patient account {row['patient_id']} was not found. "
                                "No clinic was linked."
                            )
                        else:
                            linked = link_clinic_to_user(
                                row["patient_id"],
                                clean_text(row["clinic_id"]),
                            )
                            approved = update_patient_clinic_request(
                                request_id,
                                row_number=int(row["row"]),
                                status="approved",
                            )
                            if linked and approved:
                                st.session_state["admin_action_notice"] = (
                                    f"Approved only request **{request_id}**. "
                                    f"{patient_label} is now "
                                    f"linked to {row['clinic_name']}."
                                )
                            else:
                                st.session_state["admin_action_notice"] = (
                                    f"Request {request_id} was only partially "
                                    "updated. Check the patient account and retry."
                                )
                            st.rerun()
                with reject_col:
                    if st.button(
                        "✕ Reject",
                        key=f"pcr_reject_{request_id}",
                        use_container_width=True,
                    ):
                        rejected = update_patient_clinic_request(
                            request_id,
                            row_number=int(row["row"]),
                            status="rejected",
                        )
                        st.session_state["admin_action_notice"] = (
                            f"Rejected only request **{request_id}**."
                            if rejected
                            else f"Request {request_id} could not be rejected."
                        )
                        st.rerun()


def _render_patient_clinic_requests_tab() -> None:
    st.markdown(_REQUEST_TABLES_CSS, unsafe_allow_html=True)
    st.subheader("Patient Clinic Join Requests")
    st.caption(
        "Approve links the requested clinic to the patient's account. "
        "IHS Smart Clinic stays as the primary link."
    )
    rows = list_patient_clinic_requests()
    if not rows:
        st.info("No patient clinic requests yet.")
        return
    rows.sort(key=lambda row: row.get("created_at", ""), reverse=True)
    # Pending requests on top; handled ones stay below in newest-first order.
    rows.sort(key=lambda row: clean_text(row.get("status")).casefold() != "pending")
    with st.container(key="req_table_pcr"):
        _request_table_header("pcr", _PATIENT_CLINIC_COLUMNS)
        for row in rows:
            _render_patient_clinic_request_row(row)


def admin_page() -> None:
    """Admin tabs: signup, patient records, payments, commissions, requests."""
    top_navigation("")

    # The startup intro injects full-screen CSS with overflow:hidden. Some
    # browsers keep it for a moment after login, which freezes scrolling on the
    # admin screen. Explicitly restore normal document scrolling here.
    st.markdown(
        """
        <style>
        html, body, .stApp, [data-testid="stAppViewContainer"] {
            overflow: auto !important;
            height: auto !important;
            min-height: 100vh !important;
        }
        .block-container {
            height: auto !important;
            max-height: none !important;
            overflow: visible !important;
            padding-top: 1rem !important;
        }
        div[data-testid="stButton"] {
            position: static !important;
            inset: auto !important;
            transform: none !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #ffffff !important;
            border: 1px solid #dbe4f0 !important;
            border-radius: 12px !important;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05) !important;
            padding: 8px 12px !important;
        }
        /* Admin left sidebar */
        div[class*="st-key-admin_active_tab"] div[role="radiogroup"] {
            gap: 4px !important;
        }
        div[class*="st-key-admin_active_tab"] div[role="radiogroup"] > label {
            background: transparent !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 10px 12px !important;
            margin: 0 !important;
            box-shadow: none !important;
            transition: background 0.15s ease, color 0.15s ease;
        }
        div[class*="st-key-admin_active_tab"] div[role="radiogroup"] > label:hover {
            background: #f1f5f9 !important;
        }
        /* Hide the default radio circle */
        div[class*="st-key-admin_active_tab"] div[role="radiogroup"] > label > div:first-child {
            display: none !important;
        }
        div[class*="st-key-admin_active_tab"] div[role="radiogroup"] > label div[data-testid="stMarkdownContainer"] p {
            font-size: 0.92rem !important;
            font-weight: 600 !important;
            color: #334155 !important;
            margin: 0 !important;
        }
        div[class*="st-key-admin_active_tab"] div[role="radiogroup"] > label:has(input:checked) {
            background: #eef2ff !important;
            box-shadow: inset 4px 0 0 #4f46e5 !important;
        }
        div[class*="st-key-admin_active_tab"] div[role="radiogroup"] > label:has(input:checked) div[data-testid="stMarkdownContainer"] p {
            color: #312e81 !important;
            font-weight: 700 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    detail_user_id = clean_text(st.session_state.get("account_detail_user_id"))
    if detail_user_id:
        detail_user = None
        try:
            detail_user = next(
                (
                    user
                    for user in get_all_users()
                    if clean_text(user.get("user_id")).casefold() == detail_user_id.casefold()
                ),
                None,
            )
        except Exception:
            detail_user = None
        if detail_user:
            detail_key = re.sub(r"[^a-z0-9]+", "_", detail_user_id.casefold()).strip("_")
            _account_details_dialog(detail_user, detail_key)
        else:
            st.session_state["account_detail_user_id"] = ""

    # Row actions deliberately call st.rerun() so the table reloads from the
    # sheet. Carry the result of the one clicked row across that rerun.
    notice = st.session_state.pop("admin_action_notice", None)
    if notice:
        if isinstance(notice, dict):
            st.success(notice.get("message", "Action saved."))
            wa_url = clean_text(notice.get("wa_url"))
            if wa_url:
                st.link_button(
                    "📲 Send ID & password on WhatsApp",
                    wa_url,
                    use_container_width=True,
                )
        else:
            st.success(str(notice))

    nav_options = [
        "Sign up",
        "Registration Requests",
        "Patient Records",
        "Service Assignment",
        "Commissions",
        "Clinic Requests",
        "Doctor Accounts",
        "Clinic Accounts",
        "Patient Clinics",
        "Doctor Clinics",
    ]

    with st.sidebar:
        st.markdown(
            """
            <div style="padding:6px 4px 14px 4px; margin-bottom:6px; border-bottom:1px solid #e5e7eb;">
              <div style="font-size:1rem; font-weight:800; color:#0f172a;">IHS Admin</div>
              <div style="font-size:0.76rem; color:#64748b; margin-top:3px;">Clinic management</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("MENU")
        active_admin_tab = st.radio(
            "Admin section",
            nav_options,
            key="admin_active_tab",
            label_visibility="collapsed",
        )

    st.markdown(
        f'<div style="font-size:1.35rem; font-weight:800; color:#0f172a; margin:0 0 14px 0;">{html.escape(active_admin_tab)}</div>',
        unsafe_allow_html=True,
    )

    if active_admin_tab == "Sign up":
        render_signup_form("admin_signup", auto_login=False)
    elif active_admin_tab == "Registration Requests":
        _render_registration_requests_tab()
    elif active_admin_tab == "Patient Records":
        _render_patient_records_tab()
    elif active_admin_tab == "Service Assignment":
        _render_service_assignment_tab()
    elif active_admin_tab == "Commissions":
        _render_commissions_tab()
    elif active_admin_tab == "Clinic Requests":
        _render_clinic_requests_tab()
    elif active_admin_tab == "Doctor Accounts":
        _render_doctor_accounts_tab()
    elif active_admin_tab == "Clinic Accounts":
        _render_clinic_accounts_tab()
    elif active_admin_tab == "Patient Clinics":
        _render_patient_clinic_requests_tab()
    elif active_admin_tab == "Doctor Clinics":
        _render_doctor_clinic_requests_tab()


def _load_chatbot_db():
    """Lazy import of the chatbot's Google Sheets layer (appointments/doctors)."""
    import sys
    for extra in (str(BASE_DIR), str(BASE_DIR / "clinical_chatbot")):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    import database as chatbot_db
    return chatbot_db


WEB_CLINIC_MODES = [
    "WhatsApp Chat",
    "Telephonic Call",
    "Video Call",
    "In-Patient (Admission)",
    "Home Visit",
]
WEB_CLINIC_FEE = {"GP": 1000, "Specialist": 2500}


def _consultation_mode_key(value: object) -> str:
    """Normalize a booking mode label or stored value to one lookup key."""
    return re.sub(r"[^a-z0-9]+", "_", clean_text(value).casefold()).strip("_")


def consultation_mode_guidance(value: object) -> str:
    """Short, honest explanation of what happens after booking each mode.

    Telephonic and video consults are confirmed by the clinic for now; the
    live calling room is a later addition, so the copy must not promise one.
    """
    return {
        "whatsapp_chat": "The clinic will continue the consultation with you on WhatsApp at the scheduled time.",
        "telephonic_call": "The doctor will call the number you provide at the scheduled time.",
        "phone": "The doctor will call the number you provide at the scheduled time.",
        "video_call": "The clinic will send a video-consult link on WhatsApp before the scheduled time.",
        "video": "The clinic will send a video-consult link on WhatsApp before the scheduled time.",
        "in_patient_admission": "Admission request; patient services will contact you to confirm the bed and arrival time.",
        "home_visit": "The care team will contact you to confirm the visit and share directions.",
        "in_clinic": "Please arrive at the clinic 10 minutes before your appointment.",
    }.get(_consultation_mode_key(value), "")


BOOKING_SPECIALTIES = [
    "General Physician (GP)",
    "Neurology",
    "Cardiology",
    "Dermatology",
    "Pediatrics",
    "Gynecology",
    "Orthopedics",
    "ENT",
    "Psychiatry",
    "Gastroenterology",
    "Pulmonology",
    "Endocrinology (Diabetes)",
    "Urology",
    "Nephrology",
    "Ophthalmology",
    "Oncology",
    "Dentistry",
]


def _specialty_key(value: object) -> str:
    """Loose match key so 'Neurologist', 'neurology' and 'Neuro' line up."""
    text = clean_text(value).casefold()
    if not text:
        return ""
    if "(gp)" in text or text in {"gp", "general physician", "general practitioner"}:
        return "gp"
    text = text.split(" (")[0].strip()
    for suffix in ("ologist", "ology", "ician", "ics", "ist", "y"):
        if text.endswith(suffix) and len(text) - len(suffix) >= 4:
            return text[: -len(suffix)]
    return text


def _specialty_matches(wanted: str, doctor_specialty: object) -> bool:
    have = _specialty_key(doctor_specialty)
    if not wanted or not have:
        return False
    if len(wanted) <= 3 or len(have) <= 3:  # GP, ENT: whole-word match only
        return wanted == have or wanted in have.split()
    return wanted in have or have in wanted


def _render_booking_received_panel(info: dict[str, str]) -> None:
    """Open the booking-received popup."""
    _booking_received_dialog(info)


@st.dialog("Booking received", width="medium")
def _booking_received_dialog(info: dict[str, str]) -> None:
    """Confirmation + bank-transfer payment after a doctor booking."""
    booking_id = clean_text(info.get("booking_id"))
    patient_id = clean_text(info.get("patient_id"))
    patient_name = clean_text(info.get("patient_name"))
    doctor_name = clean_text(info.get("doctor_name")) or "Clinic-assigned doctor"
    specialist = clean_text(info.get("specialist")) or "Consultation"
    when = clean_text(info.get("when"))
    mode = clean_text(info.get("mode")) or "Consultation"
    phone = clean_text(info.get("phone"))
    service_key = clean_text(info.get("service_key")) or "doctor_gp"
    label = clean_text(info.get("label")) or f"{specialist} consultation"
    amount = int(info.get("fee") or 0)
    dialog_key = clean_text(info.get("dialog_key"))

    st.success("Booking received. The clinic has your request.")
    st.markdown(f"**Reference:** `{booking_id}`")
    st.caption("Save this reference. Use it when you send the payment receipt.")
    st.markdown(
        f"""<div style="border:1px solid #dbe4f0; border-radius:12px; padding:10px 12px;
                    background:#ffffff; font-size:0.82rem; color:#0f172a; line-height:1.7;">
        <b>Patient:</b> {html.escape(patient_name)} ({html.escape(patient_id)})<br/>
        <b>Doctor:</b> {html.escape(doctor_name)}<br/>
        <b>Specialty:</b> {html.escape(specialist)}<br/>
        <b>When:</b> {html.escape(when)}<br/>
        <b>Mode:</b> {html.escape(mode)}<br/>
        <b>Contact:</b> {html.escape(phone or '-')}
        </div>""",
        unsafe_allow_html=True,
    )

    st.info(
        f"**Next step:** pay **Rs. {amount:,}** by bank transfer using the details below, "
        "then upload your receipt here or send it on WhatsApp. The clinic confirms your "
        "appointment after the payment is verified."
    )
    st.markdown(
        f"""<div style="border:1px solid #c7d2fe; border-left:5px solid #4f46e5; border-radius:12px;
                    padding:10px 12px; background:#ffffff; font-size:0.82rem; color:#1e1b4b; line-height:1.7;">
        <b>Bank:</b> {BANK_DETAILS['bank']} &nbsp;|&nbsp; <b>A/C:</b> {BANK_DETAILS['account_number']}<br/>
        <b>Title:</b> {BANK_DETAILS['account_title']}<br/>
        <b>IBAN:</b> {BANK_DETAILS['iban']}<br/>
        <b>Amount:</b> Rs. {amount:,}
        </div>""",
        unsafe_allow_html=True,
    )

    label = label or f"{specialist} consultation"
    wa_msg = _wa_receipt_message(patient_id, label, amount, booking_id)
    st.link_button("Send payment receipt on WhatsApp", _wa_link(wa_msg), use_container_width=True)

    st.markdown("#### Upload receipt of payment")
    st.caption("Attach the bank transfer receipt here (JPG, PNG, WEBP or PDF).")
    render_receipt_uploader(service_key, label, amount, booking_id, known_patient_id=patient_id)

    if st.button("Close", key=f"booking_dialog_close_{dialog_key}", use_container_width=True):
        st.session_state[f"{patient_id}_web_clinic_booking_dialog_open"] = False
        st.rerun()


def web_clinic_booking_page() -> None:
    top_navigation("Web Clinic; Book a Doctor")

    if st.button("← Back to Dashboard", key="web_clinic_back_dashboard", type="tertiary"):
        st.session_state.active_page = "dashboard"
        st.rerun()

    identity = logged_in_patient_identity()
    user_id = identity["user_id"]
    patient_name = identity.get("name", "")

    booking_state_key = f"{user_id}_last_web_clinic_booking"
    booking_dialog_key = f"{user_id}_web_clinic_booking_dialog_open"
    last_booking = st.session_state.get(booking_state_key)
    if isinstance(last_booking, dict):
        st.markdown(
            """
            <div style="border:1px solid #bbf7d0; border-radius:14px; padding:14px 16px;
                        background:#f0fdf4; margin:12px 0 10px 0;">
              <div style="font-size:1.02rem; font-weight:800; color:#166534;">Booking received</div>
              <div style="font-size:0.82rem; color:#166534; margin-top:4px;">
                Your booking is with the clinic. Open the popup to pay and upload your receipt.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("Booked", key="booking_locked_booked", disabled=True, use_container_width=True, type="primary")
        view_col, again_col = st.columns([1.7, 1])
        with view_col:
            if st.button("View booking details / pay", key="booking_reopen_dialog", use_container_width=True):
                st.session_state[booking_dialog_key] = True
                st.rerun()
        with again_col:
            if st.button("Book another appointment", key="booking_start_another", use_container_width=True):
                st.session_state.pop(booking_state_key, None)
                st.session_state.pop(booking_dialog_key, None)
                st.rerun()
        if st.session_state.get(booking_dialog_key, False):
            _render_booking_received_panel(last_booking)
        return

    allowed, _, _ = service_access_allowed(user_id, "appointment_booking")
    if not allowed:
        subscription = get_service_subscription(user_id, "appointment_booking") or {}
        render_payment_gate("appointment_booking", identity, subscription)
        return

    st.markdown(
        """
        <style>
        .stApp, [data-testid="stAppViewContainer"] {
            background: #ffffff !important;
            background-image: none !important;
        }
        .hero-wrap {
            border-radius: 22px;
            padding: 24px 28px;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            color: #0f172a;
            box-shadow: 0 14px 40px rgba(15, 23, 42, 0.10);
            position: relative; overflow: hidden;
            margin-bottom: 1.1rem;
        }
        .hero-wrap::before {
            content: ""; position: absolute; inset: auto -60px -70px auto;
            width: 260px; height: 260px; border-radius: 50%;
            background: rgba(14, 165, 183, 0.10);
        }
        .hero-brand { display:flex; align-items:center; gap:10px;
            font-size:0.72rem; letter-spacing:.16em; text-transform:uppercase;
            color:#0b3b4a; font-weight:800; margin-bottom:6px;
        }
        .hero-title { font-size: 1.6rem; font-weight: 800; letter-spacing: -0.01em; margin: 0; color:#0f172a; }
        .hero-sub   { font-size: 0.88rem; color: #475569; margin-top: 8px; max-width: 60ch; }
        .hero-chip  { display:inline-flex; align-items:center; gap:6px;
            background: #ecfeff; color:#155e75; border:1px solid #a5f3fc;
            padding:5px 12px; border-radius:999px; font-size:0.72rem; font-weight:800;
            margin-top:12px;
        }

        .section-card {
            background: #ffffff !important;
            border: 1px solid #e5e7eb !important;
            border-radius: 20px !important;
            padding: 18px 22px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 10px 28px rgba(15, 23, 42, 0.10) !important;
            margin-bottom: 14px !important;
        }
        .section-heading {
            display:flex; align-items:center; gap:10px;
            font-weight:800; color:#0b3b4a; font-size:1.02rem; margin-bottom:12px;
        }
        .section-heading .bar {
            width: 4px; height: 22px; background: #0ea5b7; border-radius: 2px;
        }

        .fee-card {
            background: #ffffff !important;
            border: 1px solid #c7d2fe !important;
            border-left: 5px solid #4f46e5 !important;
            border-radius: 16px !important;
            padding: 16px 18px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06) !important;
        }
        .fee-card .label {
            font-size:0.72rem; text-transform:uppercase; letter-spacing:.08em;
            color:#475569; font-weight:700;
        }
        .fee-card .amount {
            font-size:2rem; font-weight:800; color:#1e1b4b; line-height:1.05;
        }
        .fee-card .meta { font-size:0.78rem; color:#3730a3; margin-top:6px; }
        .fee-card .ihs { font-size:0.72rem; color:#3730a3; margin-top:6px; opacity:0.85; }

        .clinic-chip { border:1px solid #e2e8f0; border-radius:14px; padding:10px 12px;
            background:#f8fafc;
        }
        .clinic-chip b { color:#0f172a; }
        .clinic-chip span { color:#64748b; font-size:0.78rem; display:block; margin-top:2px; }
        .dash-select-hint { font-size:0.74rem; color:#64748b; margin-top:6px; }

        div[data-testid="stButton"] button[kind="primary"] {
            background: linear-gradient(135deg,#0ea5b7,#0369a1) !important;
            border: none !important; font-weight: 800 !important; letter-spacing: 0.02em !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="hero-wrap">
          <div class="hero-brand">◉  IHS &nbsp;·&nbsp; Smart E-Health </div>
          <h1 class="hero-title">Book your doctor in under a minute</h1>
          <div class="hero-sub">
            IHS Medical Web Clinic. Pick your clinic, doctor and consultation mode;
            GP Rs. 1,000 · Specialist Rs. 2,500. WhatsApp, telephonic, video, in-patient or home visit.
          </div>
          <div class="hero-chip">● 5 consultation modes · 15-minute slots · verified doctors</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    clinic = st.radio(
        "Clinic",
        [
            "IHS Smart Clinic (Web Clinic)",
            "Smart e-Health Clinic-in-Box (home service / clinical drives)",
            "PHC Smart Clinic (in-patients)",
        ],
        key="booking_clinic_choice",
        label_visibility="collapsed",
    )

    if clinic and clinic.startswith("Smart e-Health Clinic-in-Box"):
        st.markdown(
            """
            <div class="section-card" style="margin-top:12px;">
              <div class="section-heading"><span class="bar"></span>Smart e-Health Clinic-in-Box</div>
              <div style="color:#334155; font-size:0.92rem; line-height:1.5;">
                Home service (your home or office) or an on-site clinical drive for your organization.
                A dedicated team carries the full kit to your location. Send your details and the clinic
                will confirm availability and a package quote on WhatsApp.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.form("inbox_interest_form", clear_on_submit=False):
            col1, col2 = st.columns(2)
            with col1:
                phone = st.text_input("Contact phone / WhatsApp", key="inbox_phone")
                address = st.text_input("Address (home / office / organization)", key="inbox_address")
            with col2:
                inbox_date = st.date_input("Preferred date", key="inbox_date")
                hours = st.selectbox(
                    "Preferred window",
                    ["Morning (9 AM - 1 PM)", "Afternoon (1 PM - 5 PM)", "Evening (5 PM - 9 PM)"],
                    key="inbox_window",
                )
            kind = st.selectbox(
                "What do you need?",
                ["Home service (doctor at home)", "Clinical drive (organization / camp)", "Both"],
                key="inbox_kind",
            )
            notes = st.text_area("Anything the team should know?", key="inbox_notes", height=80)
            submitted = st.form_submit_button("Request callback  →", use_container_width=True, type="primary")
        if submitted:
            if not phone.strip() or not address.strip():
                st.error("Provide a contact phone/WhatsApp and an address.")
            else:
                try:
                    cb_db = _load_chatbot_db()
                    record = cb_db.create_appointment(
                        patient_id=user_id,
                        doctor_id="inbox",
                        specialist="Clinic-in-Box",
                        date=str(inbox_date),
                        duration_minutes=30,
                        reason=f"{kind} | window: {hours} | address: {address} | notes: {notes}",
                        consultation_mode="clinic-in-box",
                        contact_phone=phone,
                        doctor_name="Clinic-in-Box",
                    )
                    booking_id = getattr(record, "get", lambda *_: None)("appointment_id") if isinstance(record, dict) else ""
                    record_commission(
                        booking_id=booking_id or "INBOX",
                        patient_id=user_id,
                        patient_name=patient_name,
                        doctor_id="inbox",
                        doctor_name="Clinic-in-Box",
                        service="Clinic-in-Box",
                        fee=0.0,
                        status="tbd",
                    )
                    wa_text = (
                        f"Assalamualaikum, I requested Smart e-Health Clinic-in-Box "
                        f"({kind}) at {address} for {inbox_date}. Patient ID: {user_id}. "
                        f"Contact: {phone}. Reference: {booking_id or 'pending'}. "
                        f"Please confirm availability and quote."
                    )
                    st.success(f"Request sent! Reference: {booking_id or 'pending'}")
                    st.link_button("📲 Open WhatsApp to confirm the request",
                                   _wa_link(wa_text),
                                   use_container_width=True)
                except Exception as error:
                    st.warning(f"Could not save the request right now: {error}")
        return

    if clinic and clinic.startswith("PHC Smart Clinic"):
        st.markdown(
            """
            <div class="section-card" style="margin-top:12px;">
              <div class="section-heading"><span class="bar"></span>PHC Smart Clinic; for in-patients</div>
              <div style="color:#334155; font-size:0.92rem; line-height:1.5;">
                For patients currently admitted in a Partner PHC. Provide your admission details and the
                PHC nurse will arrange your visit. Diagnosis & consultation are activated per-PHC on their package.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.form("phc_interest_form", clear_on_submit=False):
            col1, col2 = st.columns(2)
            with col1:
                phc_name = st.text_input("PHC / Facility name", key="phc_name")
                admit_date = st.date_input("Admission date", key="phc_date")
            with col2:
                phc_phone = st.text_input("Contact phone / WhatsApp", key="phc_phone")
                bed = st.text_input("Bed / Ward number", key="phc_bed")
            phc_reason = st.text_area("Why do you need the visit?", key="phc_reason", height=80)
            submitted = st.form_submit_button("Request PHC visit  →", use_container_width=True, type="primary")
        if submitted:
            if not phc_name.strip() or not phc_phone.strip():
                st.error("Provide the PHC name and a contact phone.")
            else:
                try:
                    cb_db = _load_chatbot_db()
                    record = cb_db.create_appointment(
                        patient_id=user_id,
                        doctor_id="phc",
                        specialist="PHC Smart Clinic",
                        date=str(admit_date),
                        duration_minutes=30,
                        reason=f"PHC visit request | facility: {phc_name} | bed: {bed} | notes: {phc_reason}",
                        consultation_mode="phc-smart-clinic",
                        contact_phone=phc_phone,
                        doctor_name="PHC Smart Clinic",
                    )
                    booking_id = getattr(record, "get", lambda *_: None)("appointment_id") if isinstance(record, dict) else ""
                    record_commission(
                        booking_id=booking_id or "PHC",
                        patient_id=user_id,
                        patient_name=patient_name,
                        doctor_id="phc",
                        doctor_name="PHC Smart Clinic",
                        service="PHC Smart Clinic",
                        fee=0.0,
                        status="tbd",
                    )
                    wa_text = (
                        f"Assalamualaikum, I requested a PHC Smart Clinic visit for "
                        f"{phc_name} (bed {bed}) admission date {admit_date}. "
                        f"Patient ID: {user_id}. Contact: {phc_phone}. "
                        f"Reference: {booking_id or 'pending'}. Reason: {phc_reason}."
                    )
                    st.success(f"PHC visit requested. Reference: {booking_id or 'pending'}")
                    st.link_button("📲 Open WhatsApp to confirm the request",
                                   _wa_link(wa_text),
                                   use_container_width=True)
                except Exception as error:
                    st.warning(f"Could not save the request right now: {error}")
        return

    # --- IHS Smart Clinic (Web); 5 consultation modes ------------------
    st.markdown(
        """
        <div class="section-card" style="margin-top:12px;">
          <div class="section-heading"><span class="bar"></span>How would you like to consult?</div>
          <div style="color:#334155; font-size:0.9rem; line-height:1.5;">
            Choose a doctor tier and consultation mode. GP Rs. 1,000 · Specialist Rs. 2,500.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.1, 1], gap="large")

    with col_left, st.container(border=True):
        st.markdown('<div class="section-heading"><span class="bar"></span>Your consultation</div>', unsafe_allow_html=True)

        doctor_tier = st.radio("Doctor tier",
                               ["GP (Rs. 1,000)", "Specialist (Rs. 2,500)"],
                               key="booking_doctor_tier", horizontal=True)

        consultation_mode = st.radio(
            "Consultation mode",
            WEB_CLINIC_MODES,
            key="booking_mode",
            horizontal=True,
        )
        _mode_note = consultation_mode_guidance(consultation_mode)
        if _mode_note:
            st.caption(_mode_note)

        fee = WEB_CLINIC_FEE["GP" if doctor_tier.startswith("GP") else "Specialist"]
        st.markdown(
            f"""
            <div class="fee-card">
              <div class="label">Consultation fee</div>
              <div class="amount">Rs. {fee:,}</div>
              <div class="ihs">Pay by bank transfer. After you tap Confirm, a popup shows your reference, bank details and the receipt upload.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right, st.container(border=True):
        st.markdown('<div class="section-heading"><span class="bar"></span>Your details</div>', unsafe_allow_html=True)

        try:
            cb_db = _load_chatbot_db()
            all_doctors = cb_db.get_doctor_list() if hasattr(cb_db, "get_doctor_list") else []
        except Exception:
            all_doctors = []

        # Specialty picker sits outside the form so changing it filters the
        # doctor list immediately (widgets inside st.form don't rerun).
        specialty_options = list(BOOKING_SPECIALTIES)
        for doc in all_doctors:
            doc_specialty = clean_text(doc.get("specialty"))
            if doc_specialty and doc_specialty.casefold() not in {
                s.casefold() for s in specialty_options
            }:
                specialty_options.append(doc_specialty)
        chosen_specialty = st.selectbox(
            "Specialty",
            ["Any specialty"] + specialty_options,
            key="booking_specialty_select",
            help="Pick the kind of doctor you need, e.g. Neurology for brain and nerve problems.",
        )

        if chosen_specialty == "Any specialty":
            doctors = list(all_doctors)
        else:
            wanted = _specialty_key(chosen_specialty)
            doctors = [
                d for d in all_doctors
                if _specialty_matches(wanted, d.get("specialty"))
            ]

        doctor_names = []
        for i, d in enumerate(doctors):
            name = d.get("name") or d.get("doctor_name") or f"Doctor {i+1}"
            doc_specialty = clean_text(d.get("specialty"))
            doctor_names.append(f"{name} ({doc_specialty})" if doc_specialty else name)
        doctor_choice = st.selectbox(
            "Doctor",
            (doctor_names + ["Any available"]) if doctor_names else ["Any available"],
            key="booking_doctor_select",
        )
        if chosen_specialty != "Any specialty" and not doctors:
            st.caption(
                f"No {chosen_specialty} doctor is listed yet. Book with “Any available” "
                "and the clinic will assign a suitable specialist."
            )
        chosen_doctor_id = "auto"
        chosen_doctor_name = ""
        if doctors and doctor_choice != "Any available":
            idx = doctor_names.index(doctor_choice)
            chosen_doctor_id = str(doctors[idx].get("patient_id", ""))
            chosen_doctor_name = str(doctors[idx].get("name", ""))
        elif doctors and doctor_choice == "Any available":
            chosen_doctor_id = str(doctors[0].get("patient_id", "auto"))
            chosen_doctor_name = str(doctors[0].get("name", ""))

    with col_right, st.form("booking_form", clear_on_submit=False, border=True):
        appt_date = st.date_input("Preferred date", key="booking_date")
        appt_time = st.select_slider(
            "Preferred time",
            options=["09:00","09:30","10:00","10:30","11:00","11:30","12:00",
                     "12:30","13:00","14:00","14:30","15:00","15:30","16:00","16:30",
                     "17:00","17:30","18:00","18:30","19:00","19:30","20:00","20:30"],
            value="11:00",
            key="booking_time",
        )
        phone = st.text_input("Contact phone / WhatsApp", key="booking_phone")
        reason = st.text_area("Reason for visit", key="booking_reason", height=90)
        submitted = st.form_submit_button("Confirm booking →", use_container_width=True, type="primary")
        specialty = "GP" if doctor_tier.startswith("GP") else "Specialist"

    booked_specialist = specialty
    if chosen_specialty != "Any specialty":
        booked_specialist = f"{specialty} - {chosen_specialty}"

    if submitted:
        if not phone.strip():
            st.error("A contact phone/WhatsApp is required.")
        else:
            try:
                cb_db = _load_chatbot_db()
                record = cb_db.create_appointment(
                    patient_id=user_id,
                    doctor_id=chosen_doctor_id,
                    specialist=booked_specialist,
                    date=f"{appt_date} {appt_time}",
                    duration_minutes=30,
                    reason=reason or f"Consult via {consultation_mode}",
                    consultation_mode=consultation_mode.lower().replace(" ", "_"),
                    contact_phone=phone,
                    doctor_name=chosen_doctor_name,
                )
                booking_id = getattr(record, "get", lambda *_: None)("appointment_id") if isinstance(record, dict) else ""
                department_service = "doctor_gp" if specialty == "GP" else "doctor_specialist"
                record_commission(
                    booking_id=booking_id or "BOOKING",
                    patient_id=user_id,
                    patient_name=patient_name,
                    doctor_id=chosen_doctor_id,
                    doctor_name=chosen_doctor_name or "auto",
                    service=department_service,
                    fee=float(fee),
                    status="unpaid",
                )
                upsert_service_subscription(
                    patient_id=user_id,
                    patient_name=patient_name,
                    service=department_service,
                    status="pending",
                    amount=str(fee),
                    payment_reference=booking_id or f"BKG-{user_id}",
                    verified_by="pending - awaiting WhatsApp receipt",
                )
                wa_msg = _wa_receipt_message(
                    user_id,
                    f"{booked_specialist} consult ({consultation_mode}) on {appt_date} {appt_time}",
                    fee,
                    booking_id or f"BKG-{user_id}",
                )
                booking_ref = booking_id or f"BKG-{user_id}"
                st.session_state[booking_state_key] = {
                    "booking_id": booking_ref,
                    "patient_id": user_id,
                    "patient_name": patient_name,
                    "doctor_name": chosen_doctor_name,
                    "specialist": booked_specialist,
                    "when": f"{appt_date} {appt_time}",
                    "mode": consultation_mode,
                    "phone": phone,
                    "service_key": department_service,
                    "label": f"{booked_specialist} consult ({consultation_mode}) on {appt_date} {appt_time}",
                    "fee": str(fee),
                    "dialog_key": booking_ref,
                }
                st.session_state[booking_dialog_key] = True
                st.session_state.pop("paying_for", None)
                st.rerun()
            except Exception as error:
                st.error(f"Booking could not be saved right now: {error}")


def doctor_my_bookings_page() -> None:
    top_navigation("My Appointments")

    if st.button("← Back to Dashboard", key="doctor_bookings_back_dashboard", type="tertiary"):
        st.session_state.active_page = "dashboard"
        st.rerun()

    # Same look as the chatbot cards: white rounded card, soft shadow, blue
    # actions. Scoped classes so nothing else on the portal is affected.
    st.markdown(
        """
        <style>
        .appt-card {
            background: #ffffff;
            border: 1px solid #dbe4f0;
            border-radius: 18px;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.07);
            padding: 18px 20px;
            margin-bottom: 16px;
        }
        .appt-card-head {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 12px;
        }
        .appt-name {
            font-size: 1.08rem;
            font-weight: 800;
            color: #0f172a;
        }
        .appt-meta {
            font-size: 0.82rem;
            color: #64748b;
            margin-top: 3px;
        }
        .appt-pill {
            display: inline-block;
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            white-space: nowrap;
        }
        .appt-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 10px 22px;
            margin-top: 14px;
        }
        .appt-label {
            color: #94a3b8;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        .appt-value {
            color: #0f172a;
            font-size: 0.88rem;
            font-weight: 600;
            margin-top: 1px;
            word-break: break-word;
        }
        .appt-note {
            background: #eff6ff;
            border-left: 4px solid #3b82f6;
            color: #1e3a8a;
            font-size: 0.85rem;
            padding: 9px 11px;
            border-radius: 8px;
            margin-top: 14px;
        }
        .appt-reason {
            background: #f8fafc;
            border-left: 4px solid #cbd5e1;
            color: #334155;
            font-size: 0.85rem;
            padding: 9px 11px;
            border-radius: 8px;
            margin-top: 10px;
            white-space: pre-wrap;
        }
        .appt-actions {
            margin-top: 14px;
        }
        .appt-blue-btn {
            display: inline-block;
            background: #2563eb;
            color: #ffffff !important;
            padding: 9px 16px;
            border-radius: 10px;
            font-size: 0.85rem;
            font-weight: 700;
            text-decoration: none !important;
            transition: background 0.15s ease;
        }
        .appt-blue-btn:hover {
            background: #1d4ed8;
            color: #ffffff !important;
        }
        @media (max-width: 640px) {
            .appt-card-head { flex-direction: column; }
            .appt-grid { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    import html
    from urllib.parse import quote

    user = st.session_state.get("current_user", {}) or {}
    doctor_id = clean_text(user.get("user_id"))
    st.markdown(f"Signed in as **{clean_text(user.get('full_name')) or doctor_id}** (Doctor)")

    try:
        cb_db = _load_chatbot_db()
        fn = getattr(cb_db, "get_doctor_schedule_appointments", None)
        rows = fn(doctor_id) if callable(fn) else []
    except Exception as error:
        st.warning(f"Could not load your schedule: {error}")
        rows = []

    if not rows:
        st.info("No bookings yet.")
        return

    patients_by_id: dict[str, dict[str, str]] = {}
    try:
        for account in get_all_users():
            account_id = clean_text(account.get("user_id")).casefold()
            if account_id:
                patients_by_id[account_id] = account
    except Exception:
        st.caption("Patient names could not be loaded from the account sheet. IDs are shown instead.")

    def whatsapp_number(value: str) -> str:
        digits = "".join(ch for ch in value if ch.isdigit())
        if digits.startswith("0"):
            return "92" + digits[1:]
        if digits and not digits.startswith("92"):
            return "92" + digits
        return digits

    st.markdown("**Upcoming & past appointments**")
    st.caption("Patient contact details are taken from the booking, with the account phone used as backup.")

    for row in sorted(rows, key=lambda item: clean_text(item.get("date")), reverse=True):
        reference = clean_text(row.get("appointment_id")) or "N/A"
        patient_id = clean_text(row.get("patient_id"))
        account = patients_by_id.get(patient_id.casefold(), {})
        patient_name = clean_text(account.get("full_name")) or patient_id or "N/A"
        booking_phone = clean_text(row.get("contact_phone"))
        if booking_phone.casefold().startswith("#") or "error" in booking_phone.casefold():
            booking_phone = ""
        phone = booking_phone or clean_text(account.get("contact_info")) or "N/A"
        date_time = clean_text(row.get("date")) or "N/A"
        mode = clean_text(row.get("consultation_mode")).replace("_", " ").title() or "N/A"
        reason = clean_text(row.get("reason")) or "N/A"
        status = clean_text(row.get("status")).title() or "N/A"
        booked_at = clean_text(row.get("created_at"))[:19].replace("T", " ") or "N/A"
        duration = clean_text(row.get("duration_minutes")) or "30"
        cnic = clean_text(account.get("cnic_id")) or "N/A"
        email = clean_text(account.get("email")) or "N/A"

        status_key = status.casefold()
        if status_key == "scheduled":
            pill_bg, pill_fg = "#dcfce7", "#166534"
        elif status_key in {"waitlisted", "pending"}:
            pill_bg, pill_fg = "#fef3c7", "#92400e"
        elif status_key == "completed":
            pill_bg, pill_fg = "#dbeafe", "#1e40af"
        else:
            pill_bg, pill_fg = "#fee2e2", "#991b1b"

        phone_digits = whatsapp_number(phone)
        if phone_digits:
            wa_msg = (
                f"Assalamualaikum! This is IHS regarding your appointment {reference} "
                f"on {date_time}. I am your doctor and wanted to confirm your booking."
            )
            actions_html = (
                f"<a class='appt-blue-btn' href='https://wa.me/{phone_digits}"
                f"?text={quote(wa_msg)}' target='_blank' rel='noopener'>"
                f"💬 WhatsApp {html.escape(phone)}</a>"
            )
        else:
            actions_html = "<span class='appt-meta'>No WhatsApp number on file</span>"

        mode_guidance = consultation_mode_guidance(row.get("consultation_mode"))
        guidance_html = (
            f"<div class='appt-note'>{html.escape(mode_guidance)}</div>"
            if mode_guidance
            else ""
        )

        st.markdown(
            f"""
            <div class="appt-card">
              <div class="appt-card-head">
                <div>
                  <div class="appt-name">{html.escape(patient_name)}</div>
                  <div class="appt-meta">Patient ID <b>{html.escape(patient_id or 'N/A')}</b>
                    &nbsp;·&nbsp; Reference <b>{html.escape(reference)}</b></div>
                </div>
                <span class="appt-pill" style="background:{pill_bg}; color:{pill_fg};">
                  {html.escape(status)}
                </span>
              </div>
              <div class="appt-grid">
                <div><div class="appt-label">Date &amp; time</div>
                  <div class="appt-value">{html.escape(date_time)}</div></div>
                <div><div class="appt-label">Consultation</div>
                  <div class="appt-value">{html.escape(mode)}</div></div>
                <div><div class="appt-label">Contact</div>
                  <div class="appt-value">{html.escape(phone)}</div></div>
                <div><div class="appt-label">Email</div>
                  <div class="appt-value">{html.escape(email)}</div></div>
                <div><div class="appt-label">CNIC</div>
                  <div class="appt-value">{html.escape(cnic)}</div></div>
                <div><div class="appt-label">Duration</div>
                  <div class="appt-value">{html.escape(duration)} min</div></div>
                <div><div class="appt-label">Booked</div>
                  <div class="appt-value">{html.escape(booked_at)}</div></div>
              </div>
              {guidance_html}
              <div class="appt-reason"><b>Reason:</b> {html.escape(reason)}</div>
              <div class="appt-actions">{actions_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------
# Clinic dashboard (separate from the patient dashboard)
# ---------------------------------------------------------
CLINIC_DATA_FILE = BASE_DIR / "clinic_data.json"
CLINIC_DATA_LOCK = threading.Lock()
CLINIC_DASHBOARD_TABS = [
    "Overview",
    "Our Doctors",
    "Services",
    "Appointments",
    "Clinic Profile",
]
CLINIC_SERVICE_CATEGORIES = [
    "Consultation",
    "Lab & Diagnostics",
    "Pharmacy",
    "In-Patient",
    "Home Care",
    "Other",
]


def _read_clinic_data_unlocked() -> dict:
    CLINIC_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not CLINIC_DATA_FILE.is_file():
        return {}
    try:
        records = json.loads(CLINIC_DATA_FILE.read_text(encoding="utf-8"))
        return records if isinstance(records, dict) else {}
    except Exception:
        return {}


def load_clinic_data(clinic_id: str) -> dict:
    """Load clinic-managed details (services, added doctors, contact/hours)."""
    key = clean_text(clinic_id)
    if not key:
        return {}
    with CLINIC_DATA_LOCK:
        records = _read_clinic_data_unlocked()
    saved = records.get(key, {})
    return saved if isinstance(saved, dict) else {}


def save_clinic_data(clinic_id: str, data: dict) -> None:
    key = clean_text(clinic_id)
    if not key:
        raise ValueError("A valid clinic ID is required.")
    with CLINIC_DATA_LOCK:
        records = _read_clinic_data_unlocked()
        records[key] = data
        CLINIC_DATA_FILE.write_text(
            json.dumps(records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _default_clinic_data(user: dict[str, str]) -> dict:
    """Start a clinic's services from what it entered during signup."""
    services: list[dict[str, object]] = []
    for chunk in re.split(r"[,;\n]+", clean_text(user.get("clinic_services"))):
        name = clean_text(chunk)
        if not name:
            continue
        if any(clean_text(s.get("name")).casefold() == name.casefold() for s in services):
            continue
        services.append(
            {
                "name": name,
                "category": "Consultation",
                "fee": "",
                "details": "",
                "available": True,
            }
        )
    return {
        "services": services,
        "doctors": [],
        "whatsapp": clean_text(user.get("contact_info")),
        "hours": "",
        "about": "",
        "updated_at": "",
    }


def _clinic_full_user() -> dict[str, str]:
    """Merge the signed-in clinic session with the full Users sheet row."""
    session_user = st.session_state.get("current_user", {}) or {}
    merged = dict(session_user)
    user_id = clean_text(session_user.get("user_id"))
    if user_id:
        try:
            sheet_user = find_user_by_id(user_id)
            if sheet_user:
                merged = {**sheet_user, **{k: v for k, v in merged.items() if v}}
        except Exception:
            pass
    return merged


def update_user_fields(user_id: str, fields: dict[str, str]) -> bool:
    """Update a small allow-list of user fields in the Users worksheet."""
    allowed = {"clinic_id", "clinic_name", "specialty", "contact_info"}
    clean_fields = {
        key: clean_text(value)
        for key, value in (fields or {}).items()
        if key in allowed
    }
    if not clean_fields:
        return False
    worksheet = get_users_worksheet()
    cell = worksheet.find(user_id, in_column=1)
    if cell is None:
        return False
    for key, value in clean_fields.items():
        if key not in USER_HEADERS:
            continue
        worksheet.update_cell(cell.row, USER_HEADERS.index(key) + 1, value)
    _invalidate_sheet_cache(get_all_users)
    return True


def clinic_doctor_accounts(clinic_user_id: str, clinic_label: str) -> list[dict[str, str]]:
    """Approved Doctor accounts linked to this clinic."""
    key = clean_text(clinic_user_id).casefold()
    label = clean_text(clinic_label).casefold()
    try:
        users = get_all_users()
    except Exception:
        users = []
    doctors = []
    for user in users:
        if clean_text(user.get("user_type", "")).casefold() != "doctor":
            continue
        linked_id = clean_text(user.get("clinic_id", "")).casefold()
        linked_name = clean_text(user.get("clinic_name", "")).casefold()
        linked_to_id = bool(key) and linked_id == key
        linked_to_name = (
            bool(label)
            and linked_name == label
            and linked_id in {"", DEFAULT_CLINIC_ID.casefold()}
        )
        if linked_to_id or linked_to_name:
            doctors.append(user)
    return doctors


def clinic_roster(user: dict[str, str], data: dict) -> list[dict[str, str]]:
    """All doctors this clinic offers: linked accounts plus locally added entries."""
    clinic_id = clean_text(user.get("user_id"))
    clinic_label = clean_text(user.get("clinic_name")) or clean_text(user.get("full_name"))
    entries = data.get("doctors", [])
    if not isinstance(entries, list):
        entries = []
    local_by_id = {
        clean_text(entry.get("doctor_id")).casefold(): entry
        for entry in entries
        if isinstance(entry, dict) and clean_text(entry.get("doctor_id"))
    }
    roster: list[dict[str, str]] = []
    seen: set[str] = set()
    for account in clinic_doctor_accounts(clinic_id, clinic_label):
        doc_id = clean_text(account.get("user_id"))
        seen.add(doc_id.casefold())
        local = local_by_id.get(doc_id.casefold(), {})
        specialty = clean_text(account.get("specialty")) or clean_text(local.get("specialty"))
        roster.append(
            {
                "doctor_id": doc_id,
                "name": clean_text(account.get("full_name")) or doc_id,
                "pmdc_no": clean_text(account.get("pmdc_no")),
                "specialty": specialty,
                "phone": clean_text(account.get("contact_info")),
                "tier": clean_text(local.get("tier")) or (
                    "GP" if "gp" in specialty.casefold() else "Specialist"
                ),
                "username": clean_text(local.get("username")) or clean_text(account.get("username")),
                "temp_password": clean_text(local.get("temp_password")),
                "source": "account",
            }
        )
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        doc_id = clean_text(entry.get("doctor_id"))
        if doc_id.casefold() in seen:
            continue
        seen.add(doc_id.casefold())
        roster.append(
            {
                "doctor_id": doc_id,
                "name": clean_text(entry.get("name")),
                "pmdc_no": clean_text(entry.get("pmdc_no")),
                "specialty": clean_text(entry.get("specialty")),
                "phone": clean_text(entry.get("phone")),
                "tier": clean_text(entry.get("tier")) or "Specialist",
                "username": clean_text(entry.get("username")),
                "temp_password": clean_text(entry.get("temp_password")),
                "source": "local",
            }
        )
    return [row for row in roster if row.get("name")]


def _clinic_credentials_card(user: dict[str, str]) -> None:
    login = _approved_login_for(clean_text(user.get("user_id")))
    username = login.get("username") or clean_text(user.get("username"))
    temp_password = login.get("temp_password") or "Not available (change password if needed)"
    st.markdown(
        f"""
        <div style="border:1px solid #bbf7d0; border-radius:14px; padding:14px 16px;
                    background:#f0fdf4; margin:10px 0;">
          <div style="font-size:0.95rem; font-weight:800; color:#166534;">Clinic login credentials</div>
          <div style="font-size:0.8rem; color:#166534; line-height:1.7; margin-top:5px;">
            Username: <code>{html.escape(username or 'N/A')}</code> &nbsp;|&nbsp;
            Temporary password: <code>{html.escape(temp_password)}</code><br/>
            Log in from the main page with user type <b>Smart Clinic</b> (or any clinic type).
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    phone = login.get("phone") or clean_text(user.get("contact_info"))
    digits = "".join(ch for ch in phone if ch.isdigit())
    if digits and login.get("temp_password"):
        if digits.startswith("0"):
            digits = "92" + digits[1:]
        elif not digits.startswith("92"):
            digits = "92" + digits
        message = (
            f"Assalamualaikum {clean_text(user.get('owner_name')) or clean_text(user.get('full_name'))}, "
            f"your IHS clinic account is ready.\n"
            f"Clinic: {clean_text(user.get('clinic_name'))}\n"
            f"Clinic ID: {clean_text(user.get('user_id'))}\n"
            f"Username: {username}\n"
            f"Temporary password: {login.get('temp_password')}\n"
            "Please log in and change your password. JazakAllah."
        )
        st.link_button(
            "Send clinic credentials on WhatsApp",
            "https://wa.me/" + digits + "?text=" + urllib.parse.quote(message),
            use_container_width=True,
        )


def _render_clinic_overview_tab(
    user: dict[str, str], data: dict, roster: list[dict[str, str]]
) -> None:
    clinic_label = clean_text(user.get("clinic_name")) or clean_text(user.get("full_name")) or "Clinic"
    services = data.get("services", [])
    if not isinstance(services, list):
        services = []
    try:
        cb_db = _load_chatbot_db()
        appointments = cb_db.get_appointments(active_only=False) if hasattr(cb_db, "get_appointments") else []
    except Exception:
        appointments = []
    doctor_ids = {row["doctor_id"].casefold() for row in roster if row.get("doctor_id")}
    clinic_appointments = [
        row for row in appointments
        if clean_text(row.get("doctor_id", "")).casefold() in doctor_ids
    ]
    try:
        join_requests = [
            row for row in list_patient_clinic_requests()
            if clean_text(row.get("clinic_name", "")).casefold()
            == clinic_label.casefold()
            or clean_text(row.get("clinic_id", "")).casefold()
            == clean_text(user.get("user_id")).casefold()
        ]
    except Exception:
        join_requests = []

    st.markdown(
        f"""
        <div class="welcome-hero">
            <h1>{html.escape(clinic_label)}</h1>
            <p>Clinic ID: <b>{html.escape(clean_text(user.get('user_id')))}</b>
               &nbsp;|&nbsp; {html.escape(clean_text(user.get('clinic_type')) or 'Clinic')}
               &nbsp;|&nbsp; 100 patient slots plan</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Doctors listed", len(roster))
    m2.metric("Services offered", len(services))
    m3.metric("Bookings", len(clinic_appointments))
    m4.metric("Patient join requests", len(join_requests))

    st.markdown("---")
    st.subheader("What you can do here")
    st.caption(
        "This is your clinic workspace. Add the doctors you provide, list your services, "
        "check bookings for your doctors, and keep your clinic details up to date."
    )
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown("**Provide doctors**")
        st.caption(
            "Add a doctor with PMDC No., specialty and login details. Linked doctors appear "
            "in the doctor list and can receive patient appointments."
        )
        if st.button("Go to Our Doctors", key="clinic_ov_doctors", use_container_width=True):
            st.session_state["clinic_dashboard_tab"] = "Our Doctors"
            st.rerun()
    with c2, st.container(border=True):
        st.markdown("**Manage services**")
        st.caption(
            "List consultations, lab tests, pharmacy, in-patient, home visits and other "
            "services your clinic provides."
        )
        if st.button("Go to Services", key="clinic_ov_services", use_container_width=True):
            st.session_state["clinic_dashboard_tab"] = "Services"
            st.rerun()
    c3, c4 = st.columns(2)
    with c3, st.container(border=True):
        st.markdown("**Check appointments**")
        st.caption("See bookings made with your clinic doctors and update their status.")
        if st.button("Go to Appointments", key="clinic_ov_appointments", use_container_width=True):
            st.session_state["clinic_dashboard_tab"] = "Appointments"
            st.rerun()
    with c4, st.container(border=True):
        st.markdown("**Clinic profile & login**")
        st.caption("View your registration details, WhatsApp credentials and visiting hours.")
        if st.button("Go to Clinic Profile", key="clinic_ov_profile", use_container_width=True):
            st.session_state["clinic_dashboard_tab"] = "Clinic Profile"
            st.rerun()


def _render_clinic_doctors_tab(
    user: dict[str, str], data: dict, roster: list[dict[str, str]]
) -> None:
    st.subheader("Doctors provided by this clinic")
    st.caption(
        "Add doctors with their PMDC No. and specialty. Each doctor gets a Doctor ID "
        "(D-####) and login details so they can see their appointments."
    )

    st.markdown(f"**Clinic doctors ({len(roster)})**")
    if not roster:
        st.info("No doctors added yet. Use the form below to add your first doctor.")
    else:
        for index, row in enumerate(roster):
            with st.container(border=True):
                top, actions = st.columns([6, 1.4])
                with top:
                    st.markdown(
                        f"**{html.escape(row['name'])}**"
                        f" &nbsp; <code style='color:#047857;'>{html.escape(row['doctor_id'] or 'Not linked')}</code>"
                        f" &nbsp; {html.escape(row['tier'] or 'Doctor')}"
                    )
                    st.caption(
                        f"PMDC: {html.escape(row['pmdc_no'] or 'N/A')} | "
                        f"Specialty: {html.escape(row['specialty'] or 'N/A')} | "
                        f"Phone: {html.escape(row['phone'] or 'N/A')}"
                    )
                    if row.get("username") or row.get("temp_password"):
                        st.caption(
                            f"Login: {html.escape(row['username'] or 'N/A')} | "
                            f"Temporary password: {html.escape(row['temp_password'] or 'See approval')}"
                        )
                with actions:
                    if row.get("source") == "local":
                        if st.button(
                            "Remove",
                            key=f"clinic_remove_doctor_{index}_{re.sub(r'[^a-z0-9]+', '_', row['doctor_id'].casefold())}",
                            use_container_width=True,
                        ):
                            entries = [
                                e for e in (data.get("doctors", []) or [])
                                if isinstance(e, dict)
                                and clean_text(e.get("doctor_id")).casefold()
                                != row["doctor_id"].casefold()
                            ]
                            data["doctors"] = entries
                            data["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                            save_clinic_data(clean_text(user.get("user_id")), data)
                            st.rerun()

    st.markdown("---")
    with st.container(border=True):
        st.markdown("**Add a doctor to this clinic**")
        with st.form("clinic_add_doctor_form", clear_on_submit=True):
            left, right = st.columns(2)
            with left:
                doc_name = st.text_input("Doctor full name", placeholder="Dr. Full Name")
                doc_pmdc = st.text_input("PMDC No.", placeholder="e.g. 12345")
                doc_specialty = st.selectbox("Specialty", BOOKING_SPECIALTIES)
                doc_phone = st.text_input("Phone / WhatsApp (optional)")
            with right:
                doc_tier = st.radio(
                    "Consultation tier",
                    ["GP (Rs. 1,000)", "Specialist (Rs. 2,500)"],
                    horizontal=False,
                )
                doc_hours = st.text_input("Available hours (optional)", placeholder="e.g. Mon-Sat 10 AM - 5 PM")
                doc_email = st.text_input("Email (optional)")
                doc_username = st.text_input("Preferred username (optional)")
            add_doctor = st.form_submit_button("Add doctor", use_container_width=True, type="primary")

        if add_doctor:
            import secrets

            normalized_pmdc = normalize_pmdc(doc_pmdc)
            clean_name = clean_text(doc_name)
            if not clean_name or not normalized_pmdc:
                st.error("Doctor name and PMDC No. are required.")
            elif find_user_by_pmdc(normalized_pmdc):
                st.error(f"A doctor account already exists for PMDC {normalized_pmdc}.")
            else:
                username = normalize_username(doc_username)
                if not username:
                    base = re.sub(r"[^a-z0-9]", "", clean_name.casefold()) or "doctor"
                    number = "".join(ch for ch in normalized_pmdc if ch.isdigit())[-4:]
                    username = normalize_username(f"dr{base[:10]}{number}")
                if find_user(username):
                    st.error("That username is already taken. Choose another one.")
                else:
                    temp_password = secrets.token_urlsafe(6)
                    tier = "GP" if doc_tier.startswith("GP") else "Specialist"
                    clinic_id = clean_text(user.get("user_id"))
                    clinic_label = clean_text(user.get("clinic_name")) or clean_text(user.get("full_name"))
                    try:
                        created = create_user(
                            clean_name if clean_name.casefold().startswith("dr.") else f"Dr. {clean_name}",
                            clean_text(doc_email),
                            username,
                            temp_password,
                            "Doctor",
                            "Prefer not to say",
                            profile={
                                "pmdc_no": normalized_pmdc,
                                "specialty": clean_text(doc_specialty),
                                "contact_info": clean_text(doc_phone),
                                "clinic_id": clinic_id,
                                "clinic_name": clinic_label,
                                "owner_name": clean_text(user.get("owner_name")),
                            },
                        )
                        doctor_id = clean_text(created.get("user_id"))
                        try:
                            cb_db = _load_chatbot_db()
                            if hasattr(cb_db, "create_doctor"):
                                cb_db.create_doctor(
                                    doctor_id=doctor_id,
                                    name=clean_text(created.get("full_name")),
                                    specialty=clean_text(doc_specialty),
                                )
                        except Exception:
                            pass
                        entries = data.get("doctors", [])
                        if not isinstance(entries, list):
                            entries = []
                        entries.append(
                            {
                                "doctor_id": doctor_id,
                                "name": clean_text(created.get("full_name")),
                                "pmdc_no": normalized_pmdc,
                                "specialty": clean_text(doc_specialty),
                                "phone": clean_text(doc_phone),
                                "tier": tier,
                                "hours": clean_text(doc_hours),
                                "username": username,
                                "temp_password": temp_password,
                                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            }
                        )
                        data["doctors"] = entries
                        data["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                        save_clinic_data(clinic_id, data)
                        st.success(
                            f"Doctor added. Doctor ID: **{doctor_id}** | Username: **{username}** | "
                            f"Temporary password: **{temp_password}**"
                        )
                        st.caption("Share the login details with the doctor. They can sign in as Doctor.")
                    except Exception as error:
                        st.error(f"Could not add this doctor: {error}")

    # Link existing approved doctor accounts that are not yet attached to this clinic.
    try:
        unassigned = [
            doc for doc in get_all_users()
            if clean_text(doc.get("user_type", "")).casefold() == "doctor"
            and clean_text(doc.get("clinic_id", "")).casefold() != clean_text(user.get("user_id")).casefold()
        ]
    except Exception:
        unassigned = []
    if unassigned:
        st.markdown("---")
        with st.container(border=True):
            st.markdown("**Link an existing doctor account**")
            st.caption("Attach an already approved doctor to this clinic so their appointments show here.")
            options = {
                f"{clean_text(d.get('full_name'))} ({clean_text(d.get('user_id'))})": clean_text(d.get("user_id"))
                for d in unassigned
            }
            with st.form("clinic_link_doctor_form", clear_on_submit=False):
                selected = st.selectbox("Doctor account", list(options))
                link_doctor = st.form_submit_button("Link doctor to clinic", use_container_width=True)
            if link_doctor:
                try:
                    ok = update_user_fields(
                        options[selected],
                        {
                            "clinic_id": clean_text(user.get("user_id")),
                            "clinic_name": clean_text(user.get("clinic_name"))
                            or clean_text(user.get("full_name")),
                        },
                    )
                    if ok:
                        st.success(f"Linked {selected} to this clinic.")
                        st.rerun()
                    else:
                        st.error("Could not link this doctor account.")
                except Exception as error:
                    st.error(f"Could not link this doctor account: {error}")


def _render_clinic_services_tab(user: dict[str, str], data: dict) -> None:
    st.subheader("Services this clinic provides")
    st.caption(
        "Add the services you offer, their fees and availability. IHS uses this list "
        "when publishing your clinic profile to patients."
    )
    services = data.get("services", [])
    if not isinstance(services, list):
        services = []

    with st.form("clinic_add_service_form", clear_on_submit=True):
        s1, s2, s3 = st.columns([2, 1.2, 1])
        with s1:
            name = st.text_input("Service name", placeholder="e.g. General OPD, Lab Test, Pharmacy")
        with s2:
            category = st.selectbox("Category", CLINIC_SERVICE_CATEGORIES)
        with s3:
            fee = st.text_input("Fee (optional)", placeholder="e.g. Rs. 1,000")
        details = st.text_input("Short details (optional)", placeholder="e.g. Mon-Sat, 10 AM - 5 PM")
        add_service = st.form_submit_button("Add service", use_container_width=True, type="primary")

    if add_service:
        clean_name = clean_text(name)
        if not clean_name:
            st.error("Enter a service name.")
        elif any(clean_text(s.get("name")).casefold() == clean_name.casefold() for s in services):
            st.warning("This service is already listed.")
        else:
            services.append(
                {
                    "name": clean_name,
                    "category": clean_text(category),
                    "fee": clean_text(fee),
                    "details": clean_text(details),
                    "available": True,
                }
            )
            data["services"] = services
            data["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            save_clinic_data(clean_text(user.get("user_id")), data)
            st.rerun()

    st.markdown("---")
    st.markdown(f"**Listed services ({len(services)})**")
    if not services:
        st.info("No services listed yet.")
        return
    for index, service in enumerate(services):
        if not isinstance(service, dict):
            continue
        with st.container(border=True):
            left, right = st.columns([6, 1.4])
            with left:
                st.markdown(
                    f"**{html.escape(clean_text(service.get('name')))}**"
                    f" &nbsp; <span style='color:#64748b;font-size:0.8rem;'>"
                    f"{html.escape(clean_text(service.get('category')) or 'Other')}</span>"
                )
                st.caption(
                    f"Fee: {html.escape(clean_text(service.get('fee')) or 'On request')} | "
                    f"{html.escape(clean_text(service.get('details')) or 'No extra details')}"
                )
            with right:
                if st.button("Remove", key=f"clinic_remove_service_{index}", use_container_width=True):
                    services = [
                        s for i, s in enumerate(services)
                        if i != index
                    ]
                    data["services"] = services
                    data["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    save_clinic_data(clean_text(user.get("user_id")), data)
                    st.rerun()


def _render_clinic_appointments_tab(roster: list[dict[str, str]]) -> None:
    st.subheader("Appointments for your doctors")
    st.caption("Bookings made with the doctors listed under this clinic.")
    doctor_ids = {
        clean_text(row.get("doctor_id")).casefold(): clean_text(row.get("name"))
        for row in roster
        if row.get("doctor_id")
    }
    try:
        cb_db = _load_chatbot_db()
        all_appointments = (
            cb_db.get_appointments(active_only=False)
            if hasattr(cb_db, "get_appointments")
            else []
        )
    except Exception as error:
        st.warning(f"Could not load appointments right now: {error}")
        return

    appointments = [
        row for row in all_appointments
        if clean_text(row.get("doctor_id", "")).casefold() in doctor_ids
    ]
    if not appointments:
        st.info("No appointments for your doctors yet.")
        return

    appointments.sort(
        key=lambda row: clean_text(row.get("date")) + clean_text(row.get("created_at")),
        reverse=True,
    )
    for row in appointments:
        appointment_id = clean_text(row.get("appointment_id"))
        status = clean_text(row.get("status")) or "active"
        with st.container(border=True):
            head, action = st.columns([6, 1.4])
            with head:
                st.markdown(
                    f"**{appointment_id}** &nbsp; <code>{html.escape(status)}</code>"
                )
                st.caption(
                    f"Doctor: {html.escape(doctor_ids.get(clean_text(row.get('doctor_id')).casefold(), clean_text(row.get('doctor_name')) or 'N/A'))}"
                    f" | Patient ID: {html.escape(clean_text(row.get('patient_id')) or 'N/A')}"
                    f" | Date: {html.escape(clean_text(row.get('date')) or 'N/A')}"
                    f" | Mode: {html.escape(clean_text(row.get('consultation_mode')) or 'N/A')}"
                )
                if clean_text(row.get("reason")):
                    st.caption(f"Reason: {html.escape(clean_text(row.get('reason')))}")
                if clean_text(row.get("contact_phone")):
                    st.caption(f"Contact: {html.escape(clean_text(row.get('contact_phone')))}")
            with action:
                if status.casefold() not in {"completed", "cancelled"}:
                    if st.button(
                        "Mark completed",
                        key=f"clinic_complete_{re.sub(r'[^a-z0-9]+', '_', appointment_id.casefold())}",
                        use_container_width=True,
                    ):
                        try:
                            if cb_db.update_appointment(appointment_id, {"status": "completed"}):
                                st.success(f"Appointment {appointment_id} marked completed.")
                                st.rerun()
                            else:
                                st.error("Appointment could not be updated.")
                        except Exception as error:
                            st.error(f"Could not update appointment: {error}")


def _render_clinic_profile_tab(user: dict[str, str], data: dict) -> None:
    st.subheader("Clinic profile")
    st.caption("Your approved clinic details, login credentials and contact settings.")

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="font-size:1rem; font-weight:800; color:#0f172a;">
              {html.escape(clean_text(user.get('clinic_name')) or clean_text(user.get('full_name')) or 'Clinic')}
              <code style="color:#047857;">{html.escape(clean_text(user.get('user_id')))}</code>
            </div>
            <div style="font-size:0.8rem; color:#475569; line-height:1.8; margin-top:5px;">
              Type: {html.escape(clean_text(user.get('clinic_type')) or 'N/A')} &nbsp;|&nbsp;
              Owner: {html.escape(clean_text(user.get('owner_name')) or clean_text(user.get('full_name')) or 'N/A')} &nbsp;|&nbsp;
              CNIC: {html.escape(clean_text(user.get('cnic_id')) or 'N/A')}<br/>
              Registration / licence no.: {html.escape(clean_text(user.get('clinic_registration_no')) or 'N/A')} &nbsp;|&nbsp;
              doctors declared at signup: {html.escape(clean_text(user.get('clinic_doctors_count')) or 'N/A')}<br/>
              WhatsApp / phone: {html.escape(clean_text(user.get('contact_info')) or 'N/A')} &nbsp;|&nbsp;
              Email: {html.escape(clean_text(user.get('email')) or 'N/A')}<br/>
              Address: {html.escape(clean_text(user.get('address')) or 'N/A')}<br/>
              Signup services: {html.escape(clean_text(user.get('clinic_services')) or 'N/A')}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "Clinic registration: Rs. 14,000 (100 patient slots). Services unlock: Rs. 28,000 after registration "
            "(usage limit to be confirmed). Clinic shares 20% revenue with IHS; each patient Rs. 280 registration also adds to IHS revenue."
        )

    _clinic_credentials_card(user)

    st.markdown("---")
    with st.container(border=True):
        st.markdown("**Update clinic contact details**")
        with st.form("clinic_profile_form", clear_on_submit=False):
            whatsapp = st.text_input(
                "WhatsApp / phone for patients",
                value=clean_text(data.get("whatsapp")) or clean_text(user.get("contact_info")),
            )
            hours = st.text_input(
                "Visiting hours",
                value=clean_text(data.get("hours")),
                placeholder="e.g. Mon-Sat 9 AM - 6 PM",
            )
            about = st.text_area(
                "About this clinic",
                value=clean_text(data.get("about")),
                height=90,
            )
            save_profile = st.form_submit_button("Save clinic details", use_container_width=True, type="primary")
        if save_profile:
            data["whatsapp"] = clean_text(whatsapp)
            data["hours"] = clean_text(hours)
            data["about"] = clean_text(about)
            data["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            save_clinic_data(clean_text(user.get("user_id")), data)
            st.success("Clinic details saved.")

    try:
        clinic_label = clean_text(user.get("clinic_name")) or clean_text(user.get("full_name"))
        join_requests = [
            row for row in list_patient_clinic_requests()
            if clean_text(row.get("clinic_name", "")).casefold() == clinic_label.casefold()
            or clean_text(row.get("clinic_id", "")).casefold()
            == clean_text(user.get("user_id")).casefold()
        ]
    except Exception:
        join_requests = []
    if join_requests:
        st.markdown("---")
        st.subheader("Patients linked / requesting this clinic")
        for row in join_requests:
            st.caption(
                f"{clean_text(row.get('patient_name')) or clean_text(row.get('patient_id'))} "
                f"({clean_text(row.get('patient_id'))}) - {clean_text(row.get('status')) or 'pending'}"
            )


def clinic_dashboard_page() -> None:
    """Dedicated workspace for approved clinic accounts."""
    top_navigation("Clinic Dashboard")
    user = _clinic_full_user()
    clinic_id = clean_text(user.get("user_id"))
    clinic_label = (
        clean_text(user.get("clinic_name"))
        or clean_text(user.get("full_name"))
        or "Clinic"
    )
    data = load_clinic_data(clinic_id)
    if not data:
        data = _default_clinic_data(user)
    data.setdefault("services", [])
    data.setdefault("doctors", [])
    roster = clinic_roster(user, data)

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding:6px 4px 14px 4px; margin-bottom:6px; border-bottom:1px solid #e5e7eb;">
              <div style="font-size:1rem; font-weight:800; color:#0f172a;">{html.escape(clinic_label)}</div>
              <div style="font-size:0.76rem; color:#64748b; margin-top:3px;">
                {html.escape(clinic_id)} &middot; Clinic Dashboard
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("CLINIC MENU")
        active_tab = st.radio(
            "Clinic section",
            CLINIC_DASHBOARD_TABS,
            key="clinic_dashboard_tab",
            label_visibility="collapsed",
        )

    if active_tab == "Overview":
        _render_clinic_overview_tab(user, data, roster)
    elif active_tab == "Our Doctors":
        _render_clinic_doctors_tab(user, data, roster)
    elif active_tab == "Services":
        _render_clinic_services_tab(user, data)
    elif active_tab == "Appointments":
        _render_clinic_appointments_tab(roster)
    elif active_tab == "Clinic Profile":
        _render_clinic_profile_tab(user, data)


def dashboard_page() -> None:
    top_navigation("")

    signup_user_id = st.session_state.pop("signup_user_id", "")
    if signup_user_id:
        st.success(
            f"Account created successfully. Your unique User ID is "
            f"**{signup_user_id}**. Save it for future patient searches."
        )

    st.markdown(
        """
        <div class="welcome-hero">
            <h1>Welcome to SMART CLINIC</h1>
            <p>Your account is connected. Select a block below to continue.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    is_doctor = current_user_is_doctor()
    is_clinic = current_user_is_clinic()

    if is_clinic:
        clinic_user = st.session_state.get("current_user", {}) or {}
        clinic_label = clean_text(clinic_user.get("clinic_name")) or clean_text(
            clinic_user.get("full_name")
        )
        st.markdown(
            f"""
            <div style="border:1px solid #a7f3d0; border-radius:14px; padding:14px 16px;
                        background:#ecfdf5; margin:12px 0;">
              <div style="font-size:1rem; font-weight:800; color:#065f46;">
                {html.escape(clinic_label or "Clinic account")}
              </div>
              <div style="font-size:0.78rem; color:#047857; margin-top:4px; line-height:1.6;">
                Clinic ID: <b>{html.escape(clean_text(clinic_user.get("user_id")))}</b>
                &nbsp;|&nbsp; Type: {html.escape(clean_text(clinic_user.get("clinic_type")) or "-")}
                &nbsp;|&nbsp; Owner: {html.escape(clean_text(clinic_user.get("owner_name")) or "-")}
                &nbsp;|&nbsp; Doctors: {html.escape(clean_text(clinic_user.get("clinic_doctors_count")) or "-")}
              </div>
              <div style="font-size:0.75rem; color:#047857; margin-top:4px;">
                Services: {html.escape(clean_text(clinic_user.get("clinic_services")) or "-")}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Signed clinics are visible to every signed-in user; patients additionally
    # get a check-in form for IHS, Smile Clinic and PHC Clinic.
    _render_signed_clinics_panel(for_doctor=is_doctor, key_prefix="dashboard")
    if not is_doctor and not is_clinic:
        _render_clinic_checkin_panel(st.session_state.get("current_user", {}) or {})
    st.markdown("---")

    # Patient service cards are locked until the admin verifies the payment
    # and marks the matching service Active. Until then the card shows its fee
    # instead of an Open button. Doctors and admins keep direct access.
    dashboard_patient_id = clean_text(
        (st.session_state.get("current_user") or {}).get("user_id", "")
    )
    SERVICE_CARD_FEES = {
        "heart_disease": (
            "Heart Disease Diagnosis", "AI cardiac risk screening", 840, "heart_disease"
        ),
        "brain_stroke": (
            "Brain Stroke Diagnosis", "AI stroke risk assessment", 840, "brain_stroke"
        ),
        "breast_cancer": (
            "Breast Cancer Diagnosis", "AI breast cancer screening", 840, "breast_cancer"
        ),
        "full_diagnostics": (
            "Full initial diagnostics", "Full AI diagnostic report", 840, "full_diagnostics"
        ),
        "appointment_booking": (
            "Appointment booking", "Book a doctor consultation", 560, "appointment_booking"
        ),
    }

    # Read the payments sheet once, not once per card.
    _patient_subscriptions = list_service_subscriptions()
    _active_services = {
        clean_text(row["service"]).casefold()
        for row in _patient_subscriptions
        if row["patient_id"] == dashboard_patient_id
        and clean_text(row["status"]).casefold() == "active"
    }

    def service_card_unlocked(service_key: str) -> bool:
        if is_clinic or current_user_is_admin():
            return True
        if is_doctor:
            if service_key.casefold() in _active_services:
                return True
            usage = doctor_service_status(dashboard_patient_id, service_key)
            return bool(usage["allowed"])
        return service_key.casefold() in _active_services

    def doctor_trial_note(service_key: str) -> str:
        if not is_doctor:
            return ""
        usage = doctor_service_status(dashboard_patient_id, service_key)
        limit = usage.get("limit")
        if limit is None:
            return ""
        if service_key.casefold() in _active_services:
            return "Paid access active."
        remaining = usage.get("remaining", 0)
        used = usage.get("used", 0)
        if remaining > 0:
            return f"Doctor testing: {remaining} of {limit} free runs left."
        return f"Free testing used ({used}/{limit}). Payment needed to continue."

    def service_pay_button(service_key: str) -> None:
        label, note, price, key = SERVICE_CARD_FEES[service_key]
        if is_doctor:
            usage = doctor_service_status(dashboard_patient_id, service_key)
            if not usage["allowed"]:
                note = f"Free trial finished ({usage['used']}/{usage['limit']} runs). Pay to continue."
        st.markdown(
            f"""<div style="margin-top:8px; padding:9px 10px; background:#fffbeb;
                        border:1px solid #fde68a; border-radius:10px;">
                  <div style="font-size:0.66rem; font-weight:800; letter-spacing:.06em;
                              text-transform:uppercase; color:#92400e;">Locked &middot; payment needed</div>
                  <div style="font-size:1.2rem; font-weight:800; color:#0f172a; margin:2px 0;">Rs. {price:,}</div>
                  <div style="font-size:0.7rem; color:#78350f;">{note}</div>
                </div>""",
            unsafe_allow_html=True,
        )
        if st.button(
            "Pay to continue" if is_doctor else "Pay to unlock",
            key=f"pay_unlock_{service_key}",
            use_container_width=True,
            type="primary",
        ):
            render_plan_payment_details((label, note, price, key), "patient", "dashboard")

    first, second, third = st.columns(3)

    with first:
        if is_doctor:
            tool_card(
                "??",
                "Heart Disease Diagnosis",
                "Enter cardiovascular health values for heart-disease risk analysis and support.",
                ready=True,
                icon_image=HEART_DISEASE_ICON_FILE,
            )
            st.caption(doctor_trial_note("heart_disease"))
            if service_card_unlocked("heart_disease"):
                if st.button(
                    "Open Heart Disease Diagnosis",
                    key="open_heart_diagnosis_doctor",
                    use_container_width=True,
                ):
                    st.session_state.active_page = "heart_disease_diagnosis"
                    st.rerun()
            else:
                service_pay_button("heart_disease")
        else:
            tool_card(
                "🫀",
                "Heart Disease Diagnosis",
                "Enter cardiovascular health values for heart-disease risk analysis and support.",
                ready=True,
                icon_image=HEART_DISEASE_ICON_FILE,
            )
            if service_card_unlocked("heart_disease"):
                if st.button(
                    "Open Heart Disease Diagnosis",
                    key="open_heart_diagnosis_patient",
                    use_container_width=True,
                ):
                    st.session_state.active_page = "heart_disease_diagnosis"
                    st.rerun()
            else:
                service_pay_button("heart_disease")

    with second:
        if is_doctor:
            tool_card(
                "??",
                "Brain Stroke Diagnosis",
                "Analyze brain-stroke related clinical information and medical imaging findings.",
                ready=True,
                icon_image=BRAIN_STROKE_ICON_FILE,
            )
            st.caption(doctor_trial_note("brain_stroke"))
            if service_card_unlocked("brain_stroke"):
                if st.button("Open Brain Stroke Diagnosis", key="open_stroke_doctor", use_container_width=True):
                    st.session_state.active_page = "brain_stroke_diagnosis"
                    st.rerun()
            else:
                service_pay_button("brain_stroke")
        else:
            tool_card(
                "🫀",
                "Brain Stroke Diagnosis",
                "Analyze brain-stroke related clinical information and medical imaging findings.",
                ready=True,
                icon_image=BRAIN_STROKE_ICON_FILE,
            )
            if service_card_unlocked("brain_stroke"):
                if st.button("Open Brain Stroke Diagnosis", key="open_stroke_patient", use_container_width=True):
                    st.session_state.active_page = "brain_stroke_diagnosis"
                    st.rerun()
            else:
                service_pay_button("brain_stroke")

    with third:
        if is_doctor:
            tool_card(
                "📅",
                "Appointments",
                "See all scheduled patient appointments, consultation mode, and reasons.",
                ready=True,
            )
            if st.button("Open Appointments", key="open_doctor_appointments", use_container_width=True):
                st.session_state.active_page = "doctor_my_bookings"
                st.rerun()
        else:
            tool_card(
                "💬",
                "Clinical Chatbot",
                "Ask medical questions and get medication guidance here.",
                ready=True,
            )
            if st.button("Open Clinical Chatbot", key="open_chatbot_patient", use_container_width=True):
                st.session_state.active_page = "clinical_chatbot"
                st.rerun()

    def render_breast_cancer_card() -> None:
        tool_card(
            "??",
            "Breast Cancer Diagnosis",
            "Analyze breast-cancer related clinical information and medical imaging findings.",
            ready=True,
            icon_image=BREAST_CANCER_ICON_FILE,
        )
        if is_doctor:
            st.caption(doctor_trial_note("breast_cancer"))
        button_key = "open_breast_cancer_doctor" if is_doctor else "open_breast_cancer_patient"
        if service_card_unlocked("breast_cancer"):
            if st.button("Open Breast Cancer Diagnosis", key=button_key, use_container_width=True):
                st.session_state.active_page = "breast_cancer_diagnosis"
                st.rerun()
        else:
            service_pay_button("breast_cancer")

    def render_user_dashboard_card() -> None:
        tool_card(
            "👤",
            "User Dashboard",
            "Manage your profile, medical history, and family/life-stage health tracking (women, child, youth, geriatric).",
            ready=True,
        )
        if st.button("Open User Dashboard", key="open_user_dashboard", use_container_width=True):
            st.session_state.active_page = "user_dashboard"
            st.rerun()

    def render_search_patient_card() -> None:
        tool_card(
            "🔎",
            "Search Patient",
            "Search patient with ID, disease or symptoms.",
            ready=True,
        )
        if st.button("Open Search Patient", key="open_patient_search", use_container_width=True):
            st.session_state.active_page = "patient_search"
            st.rerun()

    def render_agentic_diagnostic_card() -> None:
        tool_card(
            "??",
            "Full Diagnostics Scan",
            "Multi-agent diagnostic assistant with medication, safety, and readmission analysis.",
            ready=True,
        )
        if is_doctor:
            st.caption(doctor_trial_note("full_diagnostics"))
        # On hosted builds the embedded diagnostic Station is replaced by the
        # in-process Full Diagnostics page; the desktop launcher keeps the
        # original bundled sub-application.
        route = "general_diagnostics" if CLOUD_DEPLOY else "agentic_diagnostic"
        if service_card_unlocked("full_diagnostics"):
            if st.button("Open Full Diagnostics Scan", key="open_agentic_diagnostic", use_container_width=True):
                st.session_state.active_page = route
                st.rerun()
        else:
            service_pay_button("full_diagnostics")

    def render_user_dashboard_card() -> None:
        tool_card(
            "👤",
            "User Dashboard",
            "Manage your profile, medical history, and family/life-stage health tracking (women, child, youth, geriatric).",
            ready=True,
        )
        if st.button("Open User Dashboard", key="open_user_dashboard", use_container_width=True):
            st.session_state.active_page = "user_dashboard"
            st.rerun()

    def render_search_patient_card() -> None:
        tool_card(
            "🔎",
            "Search Patient",
            "Search patient with ID, disease or symptoms.",
            ready=True,
        )
        if st.button("Open Search Patient", key="open_patient_search", use_container_width=True):
            st.session_state.active_page = "patient_search"
            st.rerun()

    def render_agentic_diagnostic_card() -> None:
        tool_card(
            "??",
            "Full Diagnostics Scan",
            "Multi-agent diagnostic assistant with medication, safety, and readmission analysis.",
            ready=True,
        )
        if is_doctor:
            st.caption(doctor_trial_note("full_diagnostics"))
        # On hosted builds the embedded diagnostic Station is replaced by the
        # in-process Full Diagnostics page; the desktop launcher keeps the
        # original bundled sub-application.
        route = "general_diagnostics" if CLOUD_DEPLOY else "agentic_diagnostic"
        if service_card_unlocked("full_diagnostics"):
            if st.button("Open Full Diagnostics Scan", key="open_agentic_diagnostic", use_container_width=True):
                st.session_state.active_page = route
                st.rerun()
        else:
            service_pay_button("full_diagnostics")

    def render_book_clinic_card() -> None:
        tool_card(
            "🤝",
            "Book a Doctor Appointment",
            "Web Clinic; WhatsApp Chat, Telephonic, Video, In-Patient, or Home Visit. GP Rs. 1,000 · Specialist Rs. 2,500.",
            ready=True,
        )
        if service_card_unlocked("appointment_booking"):
            if st.button("Open Web Clinic Booking", key="open_web_clinic_booking", use_container_width=True):
                st.session_state.active_page = "web_clinic_booking"
                st.rerun()
        else:
            service_pay_button("appointment_booking")

    # Full Diagnostics Scan is available to both Patient and Doctor accounts.
    # Search Patient remains doctor-only.
    if is_doctor:
        remaining_cards = [
            render_breast_cancer_card,
            render_user_dashboard_card,
            render_agentic_diagnostic_card,
        ]
    else:
        remaining_cards = [
            render_breast_cancer_card,
            render_user_dashboard_card,
            render_agentic_diagnostic_card,
            render_book_clinic_card,
        ]
    if is_doctor:
        remaining_cards.append(render_search_patient_card)

    for row_start in range(0, len(remaining_cards), 3):
        row_cards = remaining_cards[row_start : row_start + 3]
        row_columns = st.columns(3)
        for render_card, column in zip(row_cards, row_columns):
            with column:
                render_card()


def _render_past_diagnosis_box(user_id: str, user: dict[str, str]) -> None:
    """Show saved diagnoses from medical history and the latest scan report."""
    history = load_medical_history(user_id)
    latest_report = load_latest_diagnostic_report(user_id)
    conditions = clean_text(history.get("conditions"))
    past_events = clean_text(history.get("past_events"))
    report_content = clean_text(latest_report.get("report_content"))
    generated_at = clean_text(latest_report.get("generated_at"))

    with st.container(border=True):
        st.subheader("Past Diagnosis")
        st.caption(
            "Saved from your medical history and your latest Full Diagnostics scan."
        )

        if not conditions and not past_events and not report_content:
            st.info(
                "No past diagnosis is saved yet. Add conditions or past events in "
                "Medical History, or run a Full Diagnostics Scan."
            )
            return

        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Conditions / diagnoses**")
            st.markdown(conditions or "_Not recorded_")
        with right:
            st.markdown("**Past medical events**")
            st.markdown(past_events or "_Not recorded_")

        if report_content:
            st.markdown("---")
            if generated_at:
                st.caption(f"Latest Full Diagnostics report: {generated_at}")
            with st.expander("View latest full diagnostic report", expanded=False):
                st.markdown(report_content)

            patient_info = latest_report.get("patient_info", {})
            if not isinstance(patient_info, dict):
                patient_info = {}
            patient_info = {
                **patient_info,
                "patient_id": clean_text(user.get("user_id")) or user_id,
                "patient_name": clean_text(user.get("full_name"))
                or clean_text(user.get("username"))
                or "Patient",
                "patient_age": clean_text(user.get("age")),
                "patient_gender": clean_text(user.get("gender")),
            }
            try:
                report_pdf = _general_diagnostics_pdf(report_content, patient_info)
                safe_user_id = re.sub(
                    r"[^A-Za-z0-9_-]+", "_", clean_text(user_id) or "unknown"
                )
                st.download_button(
                    "Download past diagnosis report (PDF)",
                    data=report_pdf,
                    file_name=f"past_diagnosis_{safe_user_id}.pdf",
                    mime="application/pdf",
                    key=f"download_past_diagnosis_{safe_user_id}",
                    use_container_width=True,
                )
            except Exception as error:
                st.caption(f"PDF download is unavailable: {error}")


def user_dashboard_page() -> None:
    top_navigation("User Dashboard")

    # Page-specific pastel lavender palette requested for the User Dashboard.
    st.markdown(
        """
        <style>
            .stApp,
            [data-testid="stAppViewContainer"] {
                background: #EDE5FF !important;
            }

            div[data-testid="stTabs"] [data-baseweb="tab-list"],
            div[data-testid="stForm"],
            div[data-testid="stVerticalBlockBorderWrapper"] {
                border-color: rgba(180, 117, 61, 0.24) !important;
            }

            div[data-testid="stForm"],
            div[data-testid="stVerticalBlockBorderWrapper"] {
                background: rgba(255, 255, 255, 0.58) !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if st.button("← Back to Smart Clinic", key="back_from_user_dashboard"):
        st.session_state.active_page = "dashboard"
        st.rerun()

    user = st.session_state.current_user
    user_id = clean_text(user.get("user_id"))

    _render_past_diagnosis_box(user_id, user)

    profile_tab, history_tab, life_stage_tab = st.tabs(["👤 Profile", "🩺 Medical History", "🌿 Family & Life-Stage Health"])

    with profile_tab:
        photo_column, details_column = st.columns([1, 2.4], gap="large")

        with photo_column:
            st.subheader("Profile photo")
            current_photo = profile_photo_path(user)
            if current_photo.is_file():
                st.image(str(current_photo), use_container_width=True)
            st.caption(
                "A default photo is shown according to gender until a profile photo is uploaded."
            )

        with details_column:
            st.subheader("Personal information")
            st.info(f"Unique User ID: **{user_id}** (cannot be edited)")

            gender_options = ["Male", "Female", "Other", "Prefer not to say"]
            current_gender = clean_text(user.get("gender"))
            gender_index = (
                gender_options.index(current_gender)
                if current_gender in gender_options
                else 0
            )

            saved_dob = clean_text(user.get("date_of_birth"))
            try:
                initial_dob = datetime.strptime(saved_dob, "%Y-%m-%d").date()
            except ValueError:
                initial_dob = datetime(2000, 1, 1).date()

            with st.form("user_profile_form", border=True):
                full_name = st.text_input(
                    "Full name",
                    value=clean_text(user.get("full_name")),
                )
                email = st.text_input(
                    "Email",
                    value=clean_text(user.get("email")),
                )

                left_field, right_field = st.columns(2)
                with left_field:
                    age = st.number_input(
                        "Age",
                        min_value=0,
                        max_value=130,
                        value=int(user.get("age")) if clean_text(user.get("age")).isdigit() else 0,
                        step=1,
                    )
                    date_of_birth = st.date_input(
                        "Date of birth",
                        value=initial_dob,
                        min_value=datetime(1900, 1, 1).date(),
                        max_value=datetime.now().date(),
                    )
                    contact_info = st.text_input(
                        "Contact information",
                        value=clean_text(user.get("contact_info")),
                        placeholder="Phone number or other contact details",
                    )

                with right_field:
                    gender = st.selectbox(
                        "Gender",
                        gender_options,
                        index=gender_index,
                    )
                    cnic_id = st.text_input(
                        "CNIC ID",
                        value=clean_text(user.get("cnic_id")),
                        placeholder="Example: 12345-1234567-1",
                    )
                    uploaded_photo = st.file_uploader(
                        "Upload profile photo",
                        type=["jpg", "jpeg", "png", "webp"],
                        help="JPG, PNG, or WEBP; maximum size 5 MB.",
                    )

                save_profile = st.form_submit_button(
                    "Save profile",
                    use_container_width=True,
                )

            if save_profile:
                if not full_name.strip():
                    st.warning("Full name is required.")
                elif not valid_email(email):
                    st.warning("Enter a valid email address.")
                elif cnic_id.strip() and not re.fullmatch(r"\d{5}-\d{7}-\d", cnic_id.strip()):
                    st.warning("CNIC ID must use the format 12345-1234567-1.")
                else:
                    try:
                        saved_photo = clean_text(user.get("profile_photo"))
                        if uploaded_photo is not None:
                            saved_photo = save_profile_photo(user_id, uploaded_photo)

                        updated_user = update_user_profile(
                            user_id,
                            {
                                "full_name": full_name,
                                "email": normalize_email(email),
                                "age": str(age),
                                "gender": gender,
                                "date_of_birth": date_of_birth.isoformat(),
                                "contact_info": contact_info,
                                "cnic_id": cnic_id,
                                "profile_photo": saved_photo,
                            },
                        )
                        save_login_session(updated_user)
                        st.session_state.active_page = "user_dashboard"
                        st.success("Your profile has been updated.")
                        st.rerun()
                    except ValueError as error:
                        st.warning(str(error))
                    except Exception as error:
                        st.error("The profile could not be saved.")
                        with st.expander("Technical error"):
                            st.code(str(error))

    with history_tab:
        medical_history_tab(user_id)

    with life_stage_tab:
        life_stage_health_tab(user_id)


def logged_in_patient_identity() -> dict[str, object]:
    """Return normalized identity fields for the currently authenticated user."""
    user = st.session_state.get("current_user", {}) or {}
    name = clean_text(user.get("full_name")) or clean_text(user.get("username")) or "Logged-in user"
    user_id = clean_text(user.get("user_id"))
    raw_age = clean_text(user.get("age"))
    try:
        age = max(0, min(150, int(float(raw_age)))) if raw_age else 0
    except (TypeError, ValueError):
        age = 0

    # Older accounts may have a date of birth saved before the separate age
    # field was populated. Use it only as an account-derived fallback.
    if age == 0:
        raw_dob = clean_text(user.get("date_of_birth"))
        if raw_dob:
            for dob_format in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y"):
                try:
                    dob = datetime.strptime(raw_dob, dob_format).date()
                    today = datetime.now().date()
                    age = today.year - dob.year - (
                        (today.month, today.day) < (dob.month, dob.day)
                    )
                    age = max(0, min(150, age))
                    break
                except ValueError:
                    continue

    gender = clean_text(user.get("gender"))
    if gender not in {"Male", "Female", "Other", "Prefer not to say"}:
        gender = "Other"
    user_type = clean_text(user.get("user_type"))
    is_doctor = user_type.casefold() == "doctor"
    is_clinic = is_clinic_user_type(user_type)
    role = "Clinic" if is_clinic else "Doctor" if is_doctor else "Patient"
    return {
        "user_id": user_id,
        "name": name,
        "age": age,
        "gender": gender,
        "is_doctor": is_doctor,
        "role": role,
        "id_label": f"{role} ID",
        "name_label": f"{role} name",
    }


# ---------------------------------------------------------
# Smart e-Health General Diagnostics integration
# ---------------------------------------------------------
def _truncate_medical_text(text: str, limit: int = 40000) -> str:
    """Keep uploaded content within a practical size for analysis."""
    clean = str(text or "").strip()
    if len(clean) <= limit:
        return clean
    return clean[:limit] + "\n\n[Content shortened because the uploaded file was very large.]"


def extract_uploaded_medical_text(uploaded_file) -> tuple[str, str]:
    """Extract readable text or metadata from a supported uploaded file."""
    from io import BytesIO

    suffix = Path(uploaded_file.name).suffix.lower()
    file_bytes = uploaded_file.getvalue()
    file_type = suffix.lstrip(".").upper() or "UNKNOWN"

    if suffix == ".pdf":
        from PyPDF2 import PdfReader

        reader = PdfReader(BytesIO(file_bytes))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return _truncate_medical_text(text), "PDF document"

    if suffix == ".docx":
        from docx import Document

        document = Document(BytesIO(file_bytes))
        parts = [paragraph.text for paragraph in document.paragraphs]
        for table in document.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        return _truncate_medical_text("\n".join(parts)), "Word document"

    if suffix in {".txt", ".md", ".rtf"}:
        return _truncate_medical_text(file_bytes.decode("utf-8", errors="replace")), "Text document"

    if suffix == ".csv":
        dataframe = pd.read_csv(BytesIO(file_bytes))
        return _truncate_medical_text(dataframe.to_string(index=False)), "CSV laboratory data"

    if suffix in {".xlsx", ".xls"}:
        workbook = pd.ExcelFile(BytesIO(file_bytes))
        sheets = []
        for sheet_name in workbook.sheet_names:
            dataframe = pd.read_excel(workbook, sheet_name=sheet_name)
            sheets.append(f"SHEET: {sheet_name}\n{dataframe.to_string(index=False)}")
        return _truncate_medical_text("\n\n".join(sheets)), "Excel laboratory data"

    if suffix in {".dcm", ".dicom"}:
        import pydicom

        dataset = pydicom.dcmread(BytesIO(file_bytes), force=True)
        metadata_fields = [
            "Modality",
            "StudyDescription",
            "SeriesDescription",
            "BodyPartExamined",
            "PatientPosition",
            "Rows",
            "Columns",
        ]
        metadata = []
        for field in metadata_fields:
            if hasattr(dataset, field):
                metadata.append(f"{field}: {getattr(dataset, field)}")
        metadata.append(
            "The DICOM pixels are not diagnosed automatically by this text-based agent. "
            "Add the radiologist's findings in the Image Findings box."
        )
        return "\n".join(metadata), "DICOM medical image metadata"

    if suffix in {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp"}:
        from PIL import Image

        image = Image.open(BytesIO(file_bytes))
        base_description = (
            f"Image file: {uploaded_file.name}; size: {image.width} x {image.height}; "
            f"format: {image.format or file_type}."
        )

        try:
            import pytesseract

            ocr_text = pytesseract.image_to_string(image).strip()
            if ocr_text:
                return _truncate_medical_text(
                    f"{base_description}\nOCR text extracted from image:\n{ocr_text}"
                ), "Medical image with OCR text"
        except Exception:
            pass

        return (
            base_description
            + " No reliable text was extracted. Add the clinical or radiology findings manually."
        ), "Medical image"

    raise ValueError(f"Unsupported file type: {suffix or uploaded_file.name}")


@st.cache_resource(show_spinner=False)
def load_general_diagnostic_agent():
    """Load the Smart e-Health diagnostic agent once."""
    diagnostic_project = configure_diagnostic_imports()

    try:
        from dotenv import load_dotenv

        # Prefer the diagnostic project's API configuration, while still
        # allowing the main dashboard to contain its own .env file.
        load_dotenv(diagnostic_project / ".env")
        load_dotenv(BASE_DIR / ".env")
    except ImportError:
        pass

    from importlib import import_module

    DiagnosticAgent = import_module(
        "agents.diagnostic_agent"
    ).DiagnosticAgent

    return DiagnosticAgent()


@st.cache_resource(show_spinner=False)
def load_embedded_diagnostics_dashboard():
    """Import the bundled Full Diagnostics sidebar app for in-process rendering.

    The desktop build launches general_diagnostics\\app.py as a second Streamlit
    server (port 8600) and embeds it in an iframe. A hosted Streamlit Cloud build
    can only run a single app, so the very same dashboard is rendered inside this
    process instead. Importing the module is safe because its st.set_page_config
    call only fires when it is executed as its own entry point.
    """
    configure_diagnostic_imports()

    from importlib import import_module

    return import_module("app")


def _general_diagnostics_pdf(report_content: str, patient_info: dict[str, object]) -> bytes:
    """Generate a PDF while supporting different fpdf2 return types."""
    configure_diagnostic_imports()
    from importlib import import_module

    PDFReportGenerator = import_module(
        "utils.pdf_generator"
    ).PDFReportGenerator

    output = PDFReportGenerator().generate_pdf_report(report_content, patient_info)
    if isinstance(output, bytes):
        return output
    if isinstance(output, bytearray):
        return bytes(output)
    if isinstance(output, str):
        return output.encode("latin-1", errors="ignore")
    return bytes(output)


def general_diagnostics_page() -> None:
    st.markdown(
        """
        <style>
            .stApp,
            [data-testid="stAppViewContainer"] {
                background: #ffffff !important;
                background-color: #ffffff !important;
                background-image: none !important;
                background-attachment: initial !important;
            }

            [data-testid="stHeader"] {
                background: #ffffff !important;
            }

            .main .block-container {
                max-width: 100% !important;
                padding-top: 1.5rem !important;
                padding-left: 0.25rem !important;
                padding-right: 0.25rem !important;
                padding-bottom: 0.25rem !important;
            }

            div[data-testid="stVerticalBlock"] {
                gap: 0.25rem !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if st.button("← Back to Dashboard", key="gd_back", type="tertiary"):
        st.session_state.active_page = "dashboard"
        st.rerun()

    identity = logged_in_patient_identity()
    allowed, message, subscription = service_access_allowed(
        str(identity["user_id"]), "full_diagnostics"
    )
    if not allowed:
        render_payment_gate("full_diagnostics", identity, subscription)
        st.stop()
    if message:
        st.info(message)
    if current_user_is_doctor() and not current_user_is_admin():
        record_service_usage(str(identity["user_id"]), "full_diagnostics")
    if message:
        st.info(message)

    # On the hosted single-app build, render the very same Full Diagnostics
    # sidebar dashboard that the desktop build shows on port 8600. It is
    # imported and drawn inside this process because Streamlit Cloud can only
    # run one app. If anything about the embedded app is unavailable, we fall
    # back to the simplified in-process form below.
    # Prefill from saved medical history before any dashboard is rendered.
    try:
        _apply_full_diagnosis_prefill(str(logged_in_patient_identity().get("user_id", "")), force=False)
    except Exception:
        pass

    if CLOUD_DEPLOY:
        try:
            embedded_dashboard = load_embedded_diagnostics_dashboard()
        except Exception as error:
            st.warning(
                "The full diagnostics dashboard could not be loaded, so the "
                f"simplified form is shown instead. ({error})"
            )
        else:
            embedded_dashboard.main()
            return

    st.markdown(
        """
        <div class="hero-box">
            <h1>🩺 Smart e-Health Full Diagnostics Scan</h1>
            <p>Enter the clinical case, notes, laboratory data and imaging findings to create a structured diagnostic-support report.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        "Educational and research use only. This tool can make mistakes and must not replace a qualified doctor, "
        "emergency service, or formal medical diagnosis."
    )
    st.caption(
        "When an OpenAI or Groq API key is configured in the .env file, entered information may be sent to that "
        "provider for analysis. Without an API key, the supplied model uses its local keyword-based fallback."
    )

    try:
        diagnostic_agent = load_general_diagnostic_agent()
        if diagnostic_agent.llm_available:
            provider_name = (diagnostic_agent.model_type or "online AI").title()
            st.success(f"Smart e-Health agent ready; {provider_name} mode.")
        else:
            st.info("Smart e-Health agent ready; local analysis mode. Add an API key for the full AI report.")
    except Exception as error:
        st.error("The Smart e-Health diagnostic agent could not be loaded.")
        st.code(str(error))
        st.stop()

    identity = logged_in_patient_identity()
    patient_column, clinical_column = st.columns([1, 2])

    with patient_column:
        st.subheader(f"👤 {identity['role']} information")
        st.caption("These identity fields are linked to the currently logged-in account.")
        patient_id = st.text_input(
            identity["id_label"],
            value=str(identity["user_id"]),
            key="gd_patient_id",
            disabled=True,
        )
        patient_name = st.text_input(
            identity["name_label"],
            value=str(identity["name"]),
            key="gd_patient_name",
            disabled=True,
        )
        patient_age = st.number_input(
            "Age",
            min_value=0,
            max_value=150,
            value=int(identity["age"]),
            step=1,
            key="gd_patient_age",
            disabled=True,
        )
        gender_options = ["Male", "Female", "Other", "Not specified"]
        identity_gender = str(identity["gender"])
        if identity_gender == "Prefer not to say":
            identity_gender = "Not specified"
        patient_gender = st.selectbox(
            "Gender",
            gender_options,
            index=gender_options.index(identity_gender) if identity_gender in gender_options else 2,
            key="gd_patient_gender",
            disabled=True,
        )

    with clinical_column:
        st.subheader("📄 Clinical input")

        if st.button("Load my saved medical details", key="gd_load_saved_details", use_container_width=False):
            _apply_full_diagnosis_prefill(str(identity.get("user_id", "")), force=True)
            st.rerun()
        st.caption("This pulls details from your User Dashboard medical history so you do not need to type them again.")
        clinical_case = st.text_area(
            "Clinical case description",
            key="gd_clinical_case",
            height=160,
            placeholder="Describe the symptoms, duration, medical history and chief complaint.",
        )
        clinical_notes = st.text_area(
            "Clinical notes",
            key="gd_clinical_notes",
            height=160,
            placeholder="Add physician observations, nursing notes, medicines or other relevant details.",
        )

    st.subheader("📁 Clinical documents and laboratory data")
    document_column, laboratory_column = st.columns(2)

    with document_column:
        uploaded_documents = st.file_uploader(
            "Upload clinical documents",
            type=["pdf", "docx", "txt", "md", "rtf", "jpg", "jpeg", "png", "tiff", "webp"],
            accept_multiple_files=True,
            key="gd_document_upload",
            help="Text is extracted from supported documents. Image OCR is used only when available.",
        )
        manual_documents = st.text_area(
            "Paste report or document text",
            key="gd_manual_documents",
            height=180,
            placeholder="Paste discharge summaries, prescriptions, reports or other supporting text.",
        )

    with laboratory_column:
        uploaded_lab_file = st.file_uploader(
            "Upload laboratory results",
            type=["csv", "xlsx", "xls"],
            key="gd_lab_upload",
        )
        manual_lab_data = st.text_area(
            "Enter lab values and vital signs",
            key="gd_manual_lab_data",
            height=180,
            placeholder="Example: Glucose 240 mg/dL, Hemoglobin 10.2 g/dL, BP 150/95 mmHg.",
        )

    st.subheader("🖼️ Medical image information")
    uploaded_images = st.file_uploader(
        "Upload medical images or DICOM files",
        type=["dcm", "dicom", "jpg", "jpeg", "png", "gif", "bmp", "tiff", "webp"],
        accept_multiple_files=True,
        key="gd_image_upload",
    )

    previewable_images = [
        image
        for image in (uploaded_images or [])
        if Path(image.name).suffix.lower() not in {".dcm", ".dicom"}
    ]
    if previewable_images:
        preview_columns = st.columns(min(3, len(previewable_images)))
        for index, image in enumerate(previewable_images):
            with preview_columns[index % len(preview_columns)]:
                st.image(image, caption=image.name, use_container_width=True)

    image_findings = st.text_area(
        "Image or radiology findings",
        key="gd_image_findings",
        height=140,
        placeholder="Enter the radiologist's findings or describe relevant observations. The agent does not reliably diagnose image pixels by itself.",
    )

    analyze_column, clear_column = st.columns(2)

    with analyze_column:
        analyze_clicked = st.button(
            "🩺 Analyze clinical case",
            key="gd_analyze",
            type="primary",
            use_container_width=True,
        )

    with clear_column:
        if st.button("🗑️ Clear General Diagnostics", key="gd_clear", use_container_width=True):
            for key in list(st.session_state.keys()):
                if key.startswith("gd_"):
                    del st.session_state[key]
            st.rerun()

    if analyze_clicked:
        has_input = any(
            [
                clinical_case.strip(),
                clinical_notes.strip(),
                manual_documents.strip(),
                manual_lab_data.strip(),
                image_findings.strip(),
                uploaded_documents,
                uploaded_lab_file,
                uploaded_images,
            ]
        )

        if not has_input:
            st.warning("Enter some clinical information or upload a supported file before analysis.")
        else:
            if current_user_is_doctor() and not current_user_is_admin():
                identity = logged_in_patient_identity()
                access_ok, access_msg, _ = service_access_allowed(str(identity["user_id"]), "full_diagnostics")
                if not access_ok:
                    st.error(access_msg)
                    st.stop()
                record_service_usage(str(identity["user_id"]), "full_diagnostics")
            document_parts = [manual_documents.strip()] if manual_documents.strip() else []
            lab_parts = [manual_lab_data.strip()] if manual_lab_data.strip() else []
            image_parts = [image_findings.strip()] if image_findings.strip() else []
            processed_types = []
            extraction_errors = []

            with st.spinner("Reading files and analyzing the clinical case..."):
                for uploaded_file in uploaded_documents or []:
                    try:
                        extracted_text, document_type = extract_uploaded_medical_text(uploaded_file)
                        document_parts.append(f"--- {uploaded_file.name} ---\n{extracted_text}")
                        processed_types.append(f"{uploaded_file.name}: {document_type}")
                    except Exception as error:
                        extraction_errors.append(f"{uploaded_file.name}: {error}")

                if uploaded_lab_file is not None:
                    try:
                        extracted_text, document_type = extract_uploaded_medical_text(uploaded_lab_file)
                        lab_parts.append(f"--- {uploaded_lab_file.name} ---\n{extracted_text}")
                        processed_types.append(f"{uploaded_lab_file.name}: {document_type}")
                    except Exception as error:
                        extraction_errors.append(f"{uploaded_lab_file.name}: {error}")

                for uploaded_file in uploaded_images or []:
                    try:
                        extracted_text, document_type = extract_uploaded_medical_text(uploaded_file)
                        image_parts.append(f"--- {uploaded_file.name} ---\n{extracted_text}")
                        processed_types.append(f"{uploaded_file.name}: {document_type}")
                    except Exception as error:
                        extraction_errors.append(f"{uploaded_file.name}: {error}")

                patient_context = (
                    f"Patient ID: {patient_id or 'Not provided'}\n"
                    f"Patient name: {patient_name or 'Not provided'}\n"
                    f"Age: {patient_age}\n"
                    f"Gender: {patient_gender}\n\n"
                    f"{clinical_case.strip()}"
                )

                results = diagnostic_agent.analyze_case(
                    clinical_case=patient_context,
                    clinical_notes=clinical_notes.strip(),
                    lab_data=_truncate_medical_text("\n\n".join(lab_parts), 60000),
                    image_findings=_truncate_medical_text("\n\n".join(image_parts), 60000),
                    documents=_truncate_medical_text("\n\n".join(document_parts), 60000),
                    document_types="\n".join(processed_types),
                )

            st.session_state.gd_analysis_results = results
            st.session_state.gd_extraction_errors = extraction_errors
            st.session_state.gd_report_patient_info = {
                "patient_id": patient_id or "Not provided",
                "patient_name": patient_name or "Not provided",
                "patient_age": patient_age,
                "patient_gender": patient_gender,
            }

    results = st.session_state.get("gd_analysis_results")
    if results:
        st.divider()
        st.subheader("📈 Diagnostic-support results")

        for extraction_error in st.session_state.get("gd_extraction_errors", []):
            st.warning(f"A file could not be fully read: {extraction_error}")

        if results.get("error"):
            st.error(results["error"])
        else:
            summary_tab, analysis_tab, report_tab = st.tabs(
                ["Summary", "Detailed analysis", "Formatted report"]
            )

            with summary_tab:
                st.info(results.get("summary", "No summary was generated."))

            with analysis_tab:
                st.markdown(results.get("diagnostic_analysis", "No detailed analysis was generated."))

            with report_tab:
                report_content = results.get("formatted_report", "No report was generated.")
                st.markdown(report_content)

            report_content = results.get("formatted_report", "No report was generated.")
            patient_info = st.session_state.get("gd_report_patient_info", {})
            report_patient_id = clean_text(patient_info.get("patient_id"))
            if report_patient_id and report_patient_id != "Not provided":
                try:
                    save_latest_diagnostic_report(
                        report_patient_id,
                        report_content,
                        patient_info,
                    )
                except OSError as error:
                    st.warning(f"The report could not be saved for later access: {error}")
            safe_patient_id = re.sub(r"[^A-Za-z0-9_-]+", "_", str(patient_info.get("patient_id", "unknown")))
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            download_pdf_column, download_text_column = st.columns(2)
            with download_pdf_column:
                try:
                    pdf_bytes = _general_diagnostics_pdf(report_content, patient_info)
                    st.download_button(
                        "📥 Download report as PDF",
                        data=pdf_bytes,
                        file_name=f"diagnostic_report_{safe_patient_id}_{timestamp}.pdf",
                        mime="application/pdf",
                        key="gd_pdf_download",
                        use_container_width=True,
                    )
                except Exception as error:
                    st.warning(f"PDF generation is unavailable: {error}")

            with download_text_column:
                st.download_button(
                    "📄 Download report as text",
                    data=report_content,
                    file_name=f"diagnostic_report_{safe_patient_id}_{timestamp}.txt",
                    mime="text/plain",
                    key="gd_text_download",
                    use_container_width=True,
                )



def heart_disease_diagnosis_page() -> None:
    """Render the supplied HDD model inside the SMART CDSS interface."""
    top_navigation("Heart Disease Diagnosis")
    identity = logged_in_patient_identity()
    allowed, message, subscription = service_access_allowed(str(identity["user_id"]), "heart_disease")
    if not allowed:
        if st.button("Back to Dashboard", key="hd_back_blocked", type="tertiary"):
            st.session_state.active_page = "dashboard"
            st.rerun()
        render_payment_gate("heart_disease", identity, subscription)
        st.stop()
    if message:
        st.info(message)

    # Page-specific pastel pink palette requested for Heart Disease Diagnosis.
    st.markdown(
        """
        <style>
            .stApp,
            [data-testid="stAppViewContainer"] {
                background: #EDBDD5 !important;
            }

            .hero-box {
                background: #EDBDD5 !important;
                border-color: rgba(130, 65, 103, 0.22) !important;
                box-shadow: 0 12px 30px rgba(130, 65, 103, 0.12) !important;
            }

            div[data-testid="stForm"] {
                border-color: rgba(130, 65, 103, 0.20) !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if st.button("← Back to Smart Clinic", key="back_from_heart_diagnosis"):
        st.session_state.active_page = "dashboard"
        st.rerun()

    st.markdown(
        """
        <div class="hero-box">
            <h1>🫀 Heart Disease Diagnosis</h1>
            <p>Enter the patient's cardiovascular measurements for Random Forest risk analysis.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "Clinical decision support only. Do not use this model as a standalone "
        "diagnosis or as a substitute for emergency or specialist care."
    )

    try:
        model, test_accuracy = load_heart_disease_model()
    except Exception as error:
        st.error("The supplied Heart Disease Diagnosis model could not be loaded.")
        st.code(str(error))
        return

    st.caption(f"Supplied Random Forest model loaded • validation accuracy: {test_accuracy:.1%}")
    identity = logged_in_patient_identity()
    st.info(
        f"Assessment for **{identity['name']}**"
        + (f" • User ID: **{identity['user_id']}**" if identity["user_id"] else "")
    )
    heart_default_age = int(identity["age"]) if int(identity["age"]) > 0 else 50
    heart_default_sex = 1 if identity["gender"] == "Male" else 0

    with st.form("heart_disease_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input(
                "Age (years)", min_value=1, max_value=120,
                value=max(1, min(120, heart_default_age)), disabled=True
            )
            sex_options = [("Female", 0), ("Male", 1)]
            sex = st.selectbox(
                "Sex", sex_options, index=heart_default_sex,
                format_func=lambda x: x[0], disabled=True
            )
            cp = st.selectbox(
                "Chest pain type",
                [("Typical angina", 0), ("Atypical angina", 1),
                 ("Non-anginal pain", 2), ("Asymptomatic", 3)],
                format_func=lambda x: x[0],
            )
            trestbps = st.number_input(
                "Resting blood pressure (mm Hg)", min_value=60, max_value=260, value=120
            )
            chol = st.number_input(
                "Serum cholesterol (mg/dL)", min_value=80, max_value=700, value=200
            )
        with c2:
            fbs = st.selectbox(
                "Fasting blood sugar > 120 mg/dL",
                [("No", 0), ("Yes", 1)],
                format_func=lambda x: x[0],
            )
            restecg = st.selectbox(
                "Resting ECG",
                [("Normal", 0), ("ST-T abnormality", 1),
                 ("Left ventricular hypertrophy", 2)],
                format_func=lambda x: x[0],
            )
            thalachh = st.number_input(
                "Maximum heart rate achieved", min_value=40, max_value=250, value=150
            )
            exang = st.selectbox(
                "Exercise-induced angina",
                [("No", 0), ("Yes", 1)],
                format_func=lambda x: x[0],
            )
        with c3:
            oldpeak = st.number_input(
                "ST depression (oldpeak)", min_value=0.0, max_value=10.0,
                value=0.0, step=0.1
            )
            slope = st.selectbox(
                "Peak exercise ST slope",
                [("Upsloping", 0), ("Flat", 1), ("Downsloping", 2)],
                format_func=lambda x: x[0],
            )
            ca = st.selectbox("Major vessels colored (0-4)", [0, 1, 2, 3, 4])
            thal = st.selectbox(
                "Thalassemia result",
                [("Unknown/normal code 0", 0), ("Normal", 1),
                 ("Fixed defect", 2), ("Reversible defect", 3)],
                format_func=lambda x: x[0],
            )

        submitted = st.form_submit_button(
            "Analyze Heart Disease Risk",
            type="primary",
            use_container_width=True,
        )

    if not submitted:
        return

    patient_data = {
        "age": float(age),
        "sex": float(sex[1]),
        "cp": float(cp[1]),
        "trestbps": float(trestbps),
        "chol": float(chol),
        "fbs": float(fbs[1]),
        "restecg": float(restecg[1]),
        "thalachh": float(thalachh),
        "exang": float(exang[1]),
        "oldpeak": float(oldpeak),
        "slope": float(slope[1]),
        "ca": float(ca),
        "thal": float(thal[1]),
    }
    input_frame = pd.DataFrame(
        [[patient_data[name] for name in HEART_DISEASE_FEATURES]],
        columns=HEART_DISEASE_FEATURES,
    )
    if current_user_is_doctor() and not current_user_is_admin():
        identity = logged_in_patient_identity()
        access_ok, access_msg, _ = service_access_allowed(str(identity["user_id"]), "heart_disease")
        if not access_ok:
            st.error(access_msg)
            st.stop()
        record_service_usage(str(identity["user_id"]), "heart_disease")
    prediction = int(model.predict(input_frame)[0])
    probability = float(model.predict_proba(input_frame)[0][1]) * 100

    if probability > 70:
        risk_level = "High Risk"
    elif probability > 40:
        risk_level = "Moderate Risk"
    else:
        risk_level = "Low Risk"

    st.subheader("Analysis result")
    m1, m2, m3 = st.columns(3)
    m1.metric("Model prediction", "Heart Disease Detected" if prediction else "No Heart Disease Detected")
    m2.metric("Estimated probability", f"{probability:.1f}%")
    m3.metric("Risk category", risk_level)

    summary = generate_heart_clinical_summary(patient_data, probability)
    if prediction:
        st.warning(summary)
    else:
        st.success(summary)


def _agentic_diagnostic_health(port: int) -> bool:
    """Return True only if the Streamlit server on this port is alive."""
    import urllib.request
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/_stcore/health", timeout=1.5
        ) as response:
            return response.status == 200
    except Exception:
        return False


def _ensure_agentic_diagnostic_server() -> tuple[bool, str, int]:
    """Start/reuse the bundled Agentic Diagnostic Streamlit app."""
    preferred = AGENTIC_DIAGNOSTIC_PORT

    cached_port = st.session_state.get("_agentic_diagnostic_port")
    if isinstance(cached_port, int) and _agentic_diagnostic_health(cached_port):
        return True, "", cached_port
    st.session_state.pop("_agentic_diagnostic_port", None)

    # Do NOT reuse arbitrary healthy Streamlit servers discovered on these
    # ports. A previous/older Agentic Diagnostic process can remain alive after
    # app.py is edited; embedding it makes newly added UI blocks appear to be
    # "missing" even though they exist in the current source. Only a port that
    # this Streamlit session previously started/verified (cached above) may be
    # reused. Otherwise start the current project on a genuinely free port.
    port = next(
        (candidate for candidate in range(preferred, preferred + 12)
         if _port_is_free(candidate)),
        None,
    )
    if port is None:
        return False, "No free local port was available for Agentic Diagnostic.", preferred

    agentic_app = AGENTIC_DIAGNOSTIC_DIR / "app.py"
    if not agentic_app.is_file():
        return False, f"Agentic Diagnostic files were not found at: {AGENTIC_DIAGNOSTIC_DIR}", port

    log_path = AGENTIC_DIAGNOSTIC_DIR / "agentic_diagnostic_server.log"
    try:
        creationflags = 0
        startupinfo = None
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

        log_handle = open(log_path, "a", encoding="utf-8")
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "app.py",
                "--server.port",
                str(port),
                "--server.address",
                "127.0.0.1",
                "--server.headless",
                "true",
                "--server.enableXsrfProtection",
                "false",
                "--server.enableCORS",
                "false",
                "--browser.gatherUsageStats",
                "false",
            ],
            cwd=str(AGENTIC_DIAGNOSTIC_DIR),
            stdout=log_handle,
            stderr=log_handle,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
            startupinfo=startupinfo,
        )

        for _ in range(40):
            if _agentic_diagnostic_health(port):
                st.session_state["_agentic_diagnostic_port"] = port
                return True, "", port
            time.sleep(0.5)

        return False, (
            "The Agentic Diagnostic service did not become healthy. "
            f"See {log_path.name} in the agentic_diagnostic folder."
        ), port
    except Exception as error:
        return False, str(error), port


def agentic_diagnostic_page() -> None:
    """Render the Agentic Diagnostic app inside SMART CDSS.

    Rendered as close to the standalone Full Diagnostics app as possible:
    no portal banner (no "Signed in as" / LOG OUT bar, no dark header), the
    page below fills with the embedded diagnostics app; only a tiny back
    affordance remains.
    """
    st.markdown(
        """
        <style>
            .stApp,
            [data-testid="stAppViewContainer"] {
                background: #ffffff !important;
                background-color: #ffffff !important;
                background-image: none !important;
                background-attachment: initial !important;
            }

            [data-testid="stHeader"] {
                background: #ffffff !important;
            }

            .main .block-container {
                max-width: 100% !important;
                padding-top: 1.5rem !important;
                padding-left: 0.25rem !important;
                padding-right: 0.25rem !important;
                padding-bottom: 0.25rem !important;
            }

            div[data-testid="stVerticalBlock"] {
                gap: 0.25rem !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if st.button("← Back to Dashboard", key="agentic_back_dashboard", type="tertiary"):
        st.session_state.active_page = "dashboard"
        st.rerun()

    identity = logged_in_patient_identity()
    allowed, message, subscription = service_access_allowed(
        str(identity["user_id"]), "full_diagnostics"
    )
    if not allowed:
        render_payment_gate("full_diagnostics", identity, subscription)
        st.stop()

    if CLOUD_DEPLOY:
        st.info(
            "The Full Diagnostics / Agentic Scan runs as a bundled local Streamlit "
            "service in the desktop version (RUN_SMART_CDSS.bat) and is not "
            "available in this hosted cloud build."
        )
        return

    running, error_message, agentic_port = _ensure_agentic_diagnostic_server()
    if not running:
        st.error("The Agentic Diagnostic interface could not be loaded.")
        with st.expander("Technical error"):
            st.code(error_message)
        return

    import streamlit.components.v1 as components

    # Include a source-version token in the iframe URL so the browser does not
    # keep displaying a cached frontend after the embedded app source changes.
    try:
        agentic_source = AGENTIC_DIAGNOSTIC_DIR / "app.py"
        source_version = str(agentic_source.stat().st_mtime_ns)
    except OSError:
        source_version = str(int(time.time()))

    components.iframe(
        f"http://127.0.0.1:{agentic_port}/?source_version={source_version}",
        height=1100,
        scrolling=True,
    )
def _port_is_free(port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False


def clinical_chatbot_page() -> None:
    """Render the bundled HTML chatbot through Streamlit's in-process bridge."""
    identity = logged_in_patient_identity()
    allowed, message, subscription = service_access_allowed(
        str(identity["user_id"]), "clinical_chatbot"
    )
    if not allowed:
        top_navigation("Clinical Chatbot")
        if st.button("← Back to Dashboard", key="chatbot_back_dashboard", type="tertiary"):
            st.session_state.active_page = "dashboard"
            st.rerun()
        render_payment_gate("clinical_chatbot", identity, subscription)
        st.stop()

    from clinical_chatbot_streamlit import render_clinical_chatbot_page
    render_clinical_chatbot_page()


def brain_stroke_diagnosis_page() -> None:
    top_navigation("Brain Stroke Diagnosis")
    identity = logged_in_patient_identity()
    allowed, message, subscription = service_access_allowed(str(identity["user_id"]), "brain_stroke")
    if not allowed:
        if st.button("Back to Dashboard", key="stroke_back_blocked", type="tertiary"):
            st.session_state.active_page = "dashboard"
            st.rerun()
        render_payment_gate("brain_stroke", identity, subscription)
        st.stop()
    if message:
        st.info(message)

    if st.button("← Back to Dashboard", key="stroke_back_dashboard"):
        st.session_state.active_page = "dashboard"
        st.rerun()

    try:
        from stroke_agent.interface import render_stroke_agent
        render_stroke_agent()
    except Exception as error:
        st.error("The Brain Stroke Diagnosis interface could not be loaded.")
        st.code(str(error))


def patient_search_page() -> None:
    if not current_user_is_doctor():
        st.session_state.active_page = "dashboard"
        st.error("Patient search is available only to doctor accounts.")
        if st.button("Return to dashboard", use_container_width=True):
            st.rerun()
        return

    top_navigation("Patient Search")

    # Page-specific pastel mint palette requested for Patient Search.
    st.markdown(
        """
        <style>
            .stApp,
            [data-testid="stAppViewContainer"] {
                background: #D0E4EE !important;
            }

            .patient-search-hero {
                background: rgba(255, 255, 255, 0.64) !important;
                border-color: rgba(39, 126, 96, 0.20) !important;
            }

            .search-tip-card,
            div[data-testid="stForm"],
            div[data-testid="stVerticalBlockBorderWrapper"] {
                background: rgba(255, 255, 255, 0.62) !important;
                border-color: rgba(39, 126, 96, 0.20) !important;
            }

            div[data-testid="stTabs"] [data-baseweb="tab-list"] {
                background: rgba(255, 255, 255, 0.62) !important;
                border-radius: 12px;
                padding: 0.15rem 0.35rem;
            }

            /* Keep read-only medical-history text fully visible. */
            div[data-testid="stTextInput"] input:disabled,
            div[data-testid="stTextArea"] textarea:disabled {
                color: #0f172a !important;
                -webkit-text-fill-color: #0f172a !important;
                opacity: 1 !important;
                background: #ffffff !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if st.button("← Back to Dashboard"):
        st.session_state.active_page = "dashboard"
        st.rerun()

    st.markdown(
        """
        <div class="patient-search-hero">
            <h1>🔎 Search Patient Records</h1>
            <p>Find a patient using an exact user ID or partial symptom and disease text.</p>
        </div>
        <div class="search-tip-grid">
            <div class="search-tip-card tip-blue">
                🪪 User ID
                <small>Search with an exact patient ID.</small>
            </div>
            <div class="search-tip-card tip-pink">
                🩺 Symptoms
                <small>Enter one or more symptom keywords.</small>
            </div>
            <div class="search-tip-card tip-green">
                💚 Disease
                <small>Search using a full or partial disease name.</small>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("patient_search_form"):
        id_column, symptom_column, disease_column = st.columns(3)

        with id_column:
            user_id = st.text_input(
                "User ID",
                placeholder="Example: P-1001",
                help="User ID matching is exact and case-insensitive.",
            )

        with symptom_column:
            symptoms = st.text_input(
                "Symptoms",
                placeholder="Example: fever",
                help="Partial, case-insensitive matching is supported.",
            )

        with disease_column:
            disease = st.text_input(
                "Disease",
                placeholder="Example: diabetes",
                help="Partial, case-insensitive matching is supported.",
            )

        submitted = st.form_submit_button(
            "Search patients",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if not any(clean_text(value) for value in (user_id, symptoms, disease)):
            st.warning("Enter a user ID, symptom, or disease before searching.")
            st.session_state.pop("patient_search_results", None)
            return

        try:
            with st.spinner("Searching patient records..."):
                st.session_state.patient_search_results = search_patients(
                    user_id=user_id,
                    symptoms=symptoms,
                    disease=disease,
                )
        except Exception as error:
            st.error("Patient records could not be searched.")
            st.code(str(error))
            st.session_state.pop("patient_search_results", None)
            return

    results = st.session_state.get("patient_search_results")

    if results is None:
        st.info("Enter at least one search field, then select **Search patients**.")
        return

    if not results:
        st.warning("No matching patient records were found.")
        return

    st.success(f"Found {len(results)} matching patient record(s).")

    records_tab, history_tab, report_tab = st.tabs(
        ["📋 Search Results", "🩺 Patient Medical History", "📄 Diagnostic Report"]
    )

    with records_tab:
        display_columns = {
            "user_id": "User ID",
            "full_name": "Full name",
            "age": "Age",
            "gender": "Gender",
            "updated_at": "Updated at",
        }
        visible_columns = list(display_columns.keys())
        result_table = pd.DataFrame(results)
        result_table = result_table.reindex(columns=visible_columns).rename(
            columns=display_columns
        )
        st.dataframe(
            result_table,
            use_container_width=True,
            hide_index=True,
        )

    with history_tab:
        patient_options = {
            f"{clean_text(record.get('full_name')) or 'Unnamed patient'} "
            f"({clean_text(record.get('user_id'))})": record
            for record in results
        }
        selected_label = st.selectbox(
            "Select patient",
            options=list(patient_options.keys()),
            help="Choose a patient from the current search results.",
        )
        selected_patient = patient_options[selected_label]
        selected_user_id = clean_text(selected_patient.get("user_id"))
        selected_history = load_medical_history(selected_user_id)

        st.info(
            f"Medical history for **{clean_text(selected_patient.get('full_name')) or 'Unnamed patient'}** "
            f"· User ID: **{selected_user_id}**"
        )

        if not selected_history.get("updated_at"):
            st.warning("This patient has not saved a medical history yet.")
        else:
            st.caption(f"Last updated: {selected_history['updated_at']}")

            first_left, first_right = st.columns(2, gap="large")
            with first_left:
                st.text_area(
                    "Medical Conditions",
                    value=selected_history["conditions"],
                    height=130,
                    disabled=True,
                    key=f"doctor_history_conditions_{selected_user_id}",
                )
                st.text_area(
                    "Current Medications",
                    value=selected_history["current_medications"],
                    height=130,
                    disabled=True,
                    key=f"doctor_history_current_medications_{selected_user_id}",
                )
                st.text_area(
                    "Past Medications",
                    value=selected_history["past_medications"],
                    height=110,
                    disabled=True,
                    key=f"doctor_history_past_medications_{selected_user_id}",
                )
                st.text_area(
                    "Family History",
                    value=selected_history["family_history"],
                    height=130,
                    disabled=True,
                    key=f"doctor_history_family_{selected_user_id}",
                )

            with first_right:
                st.text_area(
                    "Past Medical Events",
                    value=selected_history["past_events"],
                    height=130,
                    disabled=True,
                    key=f"doctor_history_events_{selected_user_id}",
                )
                st.text_area(
                    "Allergies",
                    value=selected_history["allergies"],
                    height=130,
                    disabled=True,
                    key=f"doctor_history_allergies_{selected_user_id}",
                )
                st.text_input(
                    "Smoking",
                    value=selected_history["smoking"],
                    disabled=True,
                    key=f"doctor_history_smoking_{selected_user_id}",
                )
                st.text_input(
                    "Alcohol Use",
                    value=selected_history["alcohol_use"],
                    disabled=True,
                    key=f"doctor_history_alcohol_{selected_user_id}",
                )
                st.text_input(
                    "Exercise Level",
                    value=selected_history["exercise_level"],
                    disabled=True,
                    key=f"doctor_history_exercise_{selected_user_id}",
                )
                st.text_input(
                    "Diet",
                    value=selected_history["diet"],
                    disabled=True,
                    key=f"doctor_history_diet_{selected_user_id}",
                )
                st.text_input(
                    "Sleep Pattern",
                    value=selected_history["sleep_pattern"],
                    disabled=True,
                    key=f"doctor_history_sleep_{selected_user_id}",
                )

            st.subheader("Additional Medical Information")
            extra_one, extra_two, extra_three = st.columns(3)
            with extra_one:
                st.text_area(
                    "Vaccination History",
                    value=selected_history["vaccination_history"],
                    height=100,
                    disabled=True,
                    key=f"doctor_history_vaccination_{selected_user_id}",
                )
                st.text_area(
                    "Pregnancy History",
                    value=selected_history["pregnancy_history"],
                    height=100,
                    disabled=True,
                    key=f"doctor_history_pregnancy_{selected_user_id}",
                )
            with extra_two:
                st.text_area(
                    "Blood Transfusion History",
                    value=selected_history["blood_transfusion_history"],
                    height=100,
                    disabled=True,
                    key=f"doctor_history_transfusion_{selected_user_id}",
                )
                st.text_area(
                    "Mental Health History",
                    value=selected_history["mental_health_history"],
                    height=100,
                    disabled=True,
                    key=f"doctor_history_mental_{selected_user_id}",
                )
            with extra_three:
                st.text_area(
                    "Implanted Medical Device",
                    value=selected_history["implanted_device"],
                    height=100,
                    disabled=True,
                    key=f"doctor_history_device_{selected_user_id}",
                )
                st.text_area(
                    "Other Information",
                    value=selected_history["other_information"],
                    height=100,
                    disabled=True,
                    key=f"doctor_history_other_{selected_user_id}",
                )


    with report_tab:
        report_patient_options = {
            f"{clean_text(record.get('full_name')) or 'Unnamed patient'} "
            f"({clean_text(record.get('user_id'))})": record
            for record in results
        }
        report_selected_label = st.selectbox(
            "Select patient",
            options=list(report_patient_options.keys()),
            help="Choose a patient from the current search results.",
            key="diagnostic_report_patient_select",
        )
        report_patient = report_patient_options[report_selected_label]
        report_user_id = clean_text(report_patient.get("user_id"))
        latest_report = load_latest_diagnostic_report(report_user_id)

        st.info(
            f"Latest diagnostic report for "
            f"**{clean_text(report_patient.get('full_name')) or 'Unnamed patient'}** "
            f"· User ID: **{report_user_id}**"
        )

        report_content = str(latest_report.get("report_content", "")).strip()
        if not report_content:
            st.warning("No saved diagnostic report is available for this patient.")
        else:
            generated_at = clean_text(latest_report.get("generated_at"))
            if generated_at:
                st.caption(f"Report generated: {generated_at}")

            st.markdown(report_content)

            report_patient_info = latest_report.get("patient_info", {})
            if not isinstance(report_patient_info, dict):
                report_patient_info = {}
            report_patient_info = {
                **report_patient_info,
                "patient_id": report_user_id,
                "patient_name": clean_text(report_patient.get("full_name")) or "Unnamed patient",
                "patient_age": clean_text(report_patient.get("age")),
                "patient_gender": clean_text(report_patient.get("gender")),
            }

            try:
                report_pdf = _general_diagnostics_pdf(
                    report_content,
                    report_patient_info,
                )
                safe_report_user_id = re.sub(
                    r"[^A-Za-z0-9_-]+",
                    "_",
                    report_user_id or "unknown",
                )
                st.download_button(
                    "📥 Download last report as PDF",
                    data=report_pdf,
                    file_name=f"diagnostic_report_{safe_report_user_id}.pdf",
                    mime="application/pdf",
                    key=f"download_latest_report_{safe_report_user_id}",
                    use_container_width=True,
                )
            except Exception as error:
                st.warning(f"PDF generation is unavailable: {error}")



# ---------------------------------------------------------
# Two-photo startup interface shown before SMART CDSS login
# ---------------------------------------------------------
def startup_intro_page():
    if "startup_second_screen_ready" not in st.session_state:
        st.session_state.startup_second_screen_ready = False

    st.markdown(
        """
        <style>
        [data-testid="stSidebar"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        footer {
            display: none !important;
        }

        html, body, .stApp {
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
            background: #ffffff !important;
        }

        .block-container {
            padding: 0 !important;
            max-width: 100% !important;
            width: 100vw !important;
            height: 100vh !important;
            overflow: hidden !important;
        }

        .startup-logo {
            position: fixed !important;
            top: 2.5vh !important;
            right: 3vw !important;
            left: auto !important;
            transform: none !important;
            z-index: 1000 !important;
            background: rgba(255, 255, 255, 0.94) !important;
            border-radius: 999px !important;
            padding: 4px 12px !important;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.12) !important;
        }

        .startup-logo img {
            width: 90px !important;
            height: 90px !important;
            object-fit: contain !important;
        }

        div[data-testid="stImage"] {
            position: fixed !important;
            inset: 0 !important;
            width: 100vw !important;
            height: 100vh !important;
            margin: 0 !important;
            padding: 0 !important;
            z-index: 1 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            background: #ffffff !important;
        }

        div[data-testid="stImage"] img {
            width: 100vw !important;
            height: 100vh !important;
            object-fit: contain !important;
            object-position: center !important;
        }

        div[data-testid="stButton"] {
            position: fixed !important;
            right: 4.2vw !important;
            top: 50% !important;
            transform: translateY(-50%) !important;
            z-index: 999999 !important;
            width: auto !important;
        }

        div[data-testid="stButton"] > button {
            min-width: 200px !important;
            min-height: 76px !important;
            padding: 18px 38px !important;
            border-radius: 18px !important;
            border: 3px solid #ffffff !important;
            background: #e00000 !important;
            color: #ffffff !important;
            font-size: 46px !important;
            font-weight: 700 !important;
            box-shadow: 0 10px 26px rgba(0,0,0,0.32) !important;
        }

        div[data-testid="stButton"] > button p {
            font-size: 46px !important;
            font-weight: 700 !important;
        }

        div[data-testid="stButton"] > button:hover {
            background: #b80000 !important;
            color: #ffffff !important;
            transform: scale(1.04);
        }

        div[data-testid="stButton"] > button:focus {
            outline: 4px solid #f0bd38 !important;
            outline-offset: 4px !important;
        }

        /* Phones: keep the full-screen intro usable with one thumb. */
        @media (max-width: 768px) {
            .block-container {
                height: 100dvh !important;
            }

            div[data-testid="stImage"],
            div[data-testid="stImage"] img {
                height: 100dvh !important;
            }

            .startup-logo {
                top: 1.5vh !important;
                right: 4vw !important;
            }

            .startup-logo img {
                width: 56px !important;
                height: 56px !important;
            }

            div[data-testid="stButton"] {
                right: auto !important;
                left: 50% !important;
                top: auto !important;
                bottom: 8vh !important;
                transform: translateX(-50%) !important;
            }

            div[data-testid="stButton"] > button {
                min-width: 0 !important;
                min-height: 54px !important;
                padding: 12px 30px !important;
                font-size: 1.5rem !important;
                border-radius: 14px !important;
            }

            div[data-testid="stButton"] > button p {
                font-size: 1.5rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if FLIP_LOGO_DATA:
        st.markdown(
            "<div class='startup-logo'>" + flip_logo_html(90) + "</div>",
            unsafe_allow_html=True,
        )

    if not STARTUP_SCREEN_1.exists() or not STARTUP_SCREEN_2.exists():
        st.error("Startup images are missing.")
        return

    # Process Enter immediately on its rerun so the intro is not replayed.
    if st.button("Enter", key="startup_enter_button"):
        st.session_state.startup_intro_complete = True
        st.rerun()

    image_slot = st.empty()

    # Show the first startup image only once per session.
    if not st.session_state.startup_second_screen_ready:
        image_slot.image(str(STARTUP_SCREEN_1))
        time.sleep(2)
        st.session_state.startup_second_screen_ready = True

    # Keep the second image visible while waiting for Enter.
    image_slot.image(str(STARTUP_SCREEN_2))


# ---------------------------------------------------------
# App router
# ---------------------------------------------------------
def require_registration_payment() -> bool:
    """True when the signed-in patient has a pending Rs.280 registration row.

    Legacy accounts (no Payments row) are not blocked; new accounts created
    after this rule automatically get a 'pending' row at signup and stay locked
    until the admin verifies the bank transfer / WhatsApp receipt.
    """
    user = st.session_state.get("current_user", {}) or {}
    if clean_text(user.get("user_type", "")).casefold() != "patient":
        return False
    user_id = clean_text(user.get("user_id", ""))
    if not user_id:
        return False
    try:
        sub = get_service_subscription(user_id, "registration")
    except Exception:
        return False
    if sub is None:
        return False
    return str(sub.get("status", "")).casefold() != "active"


try:
    _portal_view = clean_text(st.query_params.get("view", "")).casefold()
except Exception:
    _portal_view = ""

if _portal_view == "doctors":
    doctor_portal_page()
elif not st.session_state.startup_intro_complete:
    startup_intro_page()
elif not st.session_state.logged_in:
    login_page()
elif require_registration_payment():
    identity = logged_in_patient_identity()
    subscription = get_service_subscription(identity["user_id"], "registration") or {}
    render_payment_gate("registration", identity, subscription)
elif current_user_is_admin():
    admin_page()
elif current_user_is_clinic():
    clinic_dashboard_page()
elif (
    st.session_state.active_page == "patient_search"
    and current_user_is_doctor()
):
    patient_search_page()
elif st.session_state.active_page == "patient_search":
    st.session_state.active_page = "dashboard"
    st.warning("Patient search is available only to doctor accounts.")
    dashboard_page()
elif st.session_state.active_page == "brain_stroke_diagnosis":
    brain_stroke_diagnosis_page()
elif st.session_state.active_page == "heart_disease_diagnosis":
    heart_disease_diagnosis_page()
elif st.session_state.active_page == "breast_cancer_diagnosis":
    breast_cancer_diagnosis_page()
elif st.session_state.active_page == "clinical_chatbot":
    clinical_chatbot_page()
elif st.session_state.active_page == "general_diagnostics":
    general_diagnostics_page()
elif st.session_state.active_page == "agentic_diagnostic":
    agentic_diagnostic_page()
elif st.session_state.active_page == "user_dashboard":
    user_dashboard_page()
elif st.session_state.active_page == "web_clinic_booking":
    web_clinic_booking_page()
elif st.session_state.active_page == "doctor_my_bookings":
    doctor_my_bookings_page()
else:
    dashboard_page()
