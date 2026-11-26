# Streamlit Cloud deployment

Repo: `https://github.com/MehdiaHumais/IHS-Streamlit`

## Streamlit Cloud settings
- **Main file:** `streamlit_app.py`
- **Python version:** `3.11` (pinned in `runtime.txt`)
- **Requirements:** `requirements.txt` (installed automatically)
- **System packages:** `packages.txt` (Tesseract OCR + Poppler for PDF utilities)

## Secrets
Paste the contents of `.streamlit/secrets.example.toml` into
**App settings → Secrets** and fill in the real values:

- At least one AI provider key (`GROQ_API_KEY`, `GEMINI_API_KEY`,
  `OPENROUTER_API_KEY`, `CEREBRAS_API_KEY`, or `OPENAI_API_KEY`).
- `[service_account]` — the full Google service-account JSON (especially
  `client_email` and `private_key`).
- `[google_config.google_sheet]` — spreadsheet ID and worksheet names
  (defaults are already present in `google_config.json`).

Never commit a real `service_account.json`. Use Streamlit Secrets instead.

## Google Sheet preparation
Share the spreadsheet as **Editor** with the `client_email` from the
service account. Required tabs: `Users`, `Patients`, `DoctorClinicRequests`,
`ClinicCheckIns`, plus the appointment/payment tabs used by the app.

## URLs
- Patient/admin app: `/`
- Doctors portal: `/?view=doctors`

On a production domain, rewrite `/doctors` to `/?view=doctors` in the
reverse proxy (Streamlit itself does not rewrite paths).

## Local check
```powershell
python -m streamlit run streamlit_app.py --server.port 8503
```
