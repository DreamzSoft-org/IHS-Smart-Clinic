"""Activation bridge — the single place that turns a payment into access.

Used by the webhook server (after sig verification) and by the demo
'Pay' button fallback. Writes to the same Payments Google Sheet as the app.
"""

import os
import sys
from pathlib import Path

from .catalog import price_of

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]

PAYMENT_HEADERS = [
    "patient_id", "patient_name", "service", "status",
    "amount", "payment_reference", "verified_by", "updated_at",
]
PAYMENT_SHEET_NAME = "Payments"


def _gspread_client():
    import gspread
    from google.oauth2.service_account import Credentials

    here = Path(__file__).resolve().parent
    repo_root = here.parent
    sa_path = os.environ.get("GOOGLE_SERVICE_ACCOUNT_FILE") or str(repo_root / "service_account.json")
    creds = Credentials.from_service_account_file(sa_path, scopes=SCOPES)
    return gspread.authorize(creds)


def activate_service(patient_id: str, patient_name: str, service: str, amount: str = "",
                     payment_reference: str = "", verified_by: str = "gateway") -> bool:
    """Mark service active for a patient (creates or updates the Payments row)."""
    try:
        gc = _gspread_client()
        spreadsheet_id = os.environ.get("GOOGLE_SHEET_ID", "").strip()
        if not spreadsheet_id:
            import json
            cfg = json.loads((Path(__file__).resolve().parent.parent / "google_config.json").read_text(encoding="utf-8-sig"))
            spreadsheet_id = cfg.get("google_sheet", {}).get("spreadsheet_id") or cfg.get("spreadsheet_id", "")
        sh = gc.open_by_key(spreadsheet_id)
        try:
            ws = sh.worksheet(PAYMENT_SHEET_NAME)
        except Exception:
            ws = sh.add_worksheet(title=PAYMENT_SHEET_NAME, rows=1000, cols=len(PAYMENT_HEADERS))
        rows = ws.get_all_records(value_render_option="FORMATTED_VALUE")
        pid, svc = str(patient_id).strip().lower(), str(service).strip().lower()
        from datetime import datetime
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        for idx, row in enumerate(rows, start=2):
            if str(row.get("patient_id", "")).strip().lower() == pid and \
               str(row.get("service", "")).strip().lower() == svc:
                ws.update([[
                    patient_id, patient_name or patient_id, svc, "active",
                    str(amount or row.get("amount", "")), payment_reference or row.get("payment_reference", ""),
                    verified_by, stamp,
                ]], f"A{idx}:H{idx}", value_input_option="RAW")
                return True
        ws.append_row(
            [patient_id, patient_name or patient_id, svc, "active",
             str(amount), payment_reference, verified_by, stamp],
            value_input_option="RAW",
        )
        return True
    except Exception as exc:
        print(f"[payments.activate] failed: {exc}", file=sys.stderr)
        return False
