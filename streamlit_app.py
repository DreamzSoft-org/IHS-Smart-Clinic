"""Streamlit Cloud entry point.

Streamlit Cloud is configured to run this file. The real application lives in
``app_patient_diagnostics_fixed.py``; running it through ``runpy`` keeps every
relative asset path (logo, models, uploads) pointing at the repository root.
"""

from pathlib import Path
import runpy

APP_FILE = Path(__file__).resolve().parent / "app_patient_diagnostics_fixed.py"

if not APP_FILE.is_file():
    raise SystemExit(f"Main app file is missing: {APP_FILE}")

runpy.run_path(str(APP_FILE), run_name="__main__")
