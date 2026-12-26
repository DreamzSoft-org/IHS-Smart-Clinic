"""Cloud entry point kept for the existing Streamlit app configuration.

The real frontend shell lives in ``streamlit_app.py``; all application logic
and data live in the separate backend app.
"""

from pathlib import Path
import runpy

SHELL_FILE = Path(__file__).resolve().parent / "streamlit_app.py"
runpy.run_path(str(SHELL_FILE), run_name="__main__")
