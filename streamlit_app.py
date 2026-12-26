"""Streamlit Cloud entry point (alias).

The frontend app lives in app_patient_diagnostics_fixed.py because the existing
Cloud deployment is configured with that main file.
"""

from pathlib import Path
import runpy

MAIN_FILE = Path(__file__).resolve().parent / "app_patient_diagnostics_fixed.py"
runpy.run_path(str(MAIN_FILE), run_name="__main__")
