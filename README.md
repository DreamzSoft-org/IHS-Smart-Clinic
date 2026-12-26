# IHS × Sehat Plus — Frontend

This app is the web frontend only. Sign in, registration requests, and the full
application are served by the backend app from a separate account.

## Streamlit Cloud
- Main file: `streamlit_app.py`
- Secrets (App settings → Secrets):

```toml
[backend]
url = "https://ihsbackend.streamlit.app"
access_token = "PASTE_THE_BACKEND_ACCESS_TOKEN"
```

No credentials, Google service account, or patient/doctor data are stored here.
