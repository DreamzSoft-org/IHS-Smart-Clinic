# Mobile / responsive layout

The portal now adapts to phones and small tablets. The desktop layout is
unchanged: every responsive rule lives inside a `@media (max-width: …)` block,
so wide screens render exactly as before.

## What becomes responsive

| Area | What happens on a phone |
| --- | --- |
| Streamlit columns | Every `st.columns(...)` row stacks into one full-width column below 768 px (instead of only below Streamlit's own 640 px breakpoint), and empty spacer columns are hidden. |
| Dashboard tiles | `.tool-card` cards drop their fixed 220 px height and grow with their text. |
| Heroes / banners | `.hero-box`, `.welcome-hero`, `.patient-search-hero` and the stroke hero shrink their padding and headings. |
| Login screen | Heading scales down, form gets tighter padding, full-width buttons, and the tiled background is smaller with no fixed attachment. |
| Tabs | Scroll horizontally instead of squashing labels. |
| Tables / dataframes | Stay inside the screen and scroll horizontally. |
| Inline report grids | Two- and three-column HTML grids (patient info, vitals) collapse to one column. |
| Forms / inputs | Inputs are at least 48 px tall; buttons are 46 px tall and full width. |
| Sidebar | Caps at 88 vw so it does not cover the whole screen. |
| Startup intro | Uses `100dvh` and moves the "Enter" button to the bottom centre, hiding the desktop logo rail. |
| Chatbot | Header wraps, chat padding and bubble widths shrink; chat iframe no longer forces a 640 px minimum on short screens. |

## Where the CSS lives

- `responsive_ui.py` — shared stylesheet injected by both portal entry points
  (`app_patient_diagnostics_fixed.py` and `app_diagnostics.py`) via
  `inject_mobile_css()`.
- `general_diagnostics/app.py` — its own inline media queries, used both when
  embedded and when run standalone on port 8600.
- `general_diagnostics/static/css/style.css` — the same table/header scaling
  for the standalone stylesheet.
- `stroke_agent/interface.py` — hero, columns and tab fixes for StrokeGuard.
- `clinical_chatbot/index.html` — Tailwind page padding/bubble tweaks.
- `clinical_chatbot_streamlit.py` — page padding and a smaller minimum frame
  height for phones.

## Testing on a real phone

1. Run `RUN_SMART_CDSS.bat` once so the `.venv` and packages exist.
2. Run `RUN_SMART_CDSS_MOBILE.bat`. It binds the server to `0.0.0.0` and prints
   a `http://<your-pc-ip>:8503` address.
3. Open that address on a phone connected to the same Wi-Fi. Allow Python
   through Windows Firewall (private networks) if prompted.

The normal `RUN_SMART_CDSS.bat` still binds to `127.0.0.1` only.

### Known limitation

The separate **Agentic Diagnostic** page embeds a second Streamlit server that
is started on `127.0.0.1:8600`. That iframe only works in a browser running on
the same PC as the server, so it is not reachable from a phone. The main
portal, login, dashboards, Full Diagnostics (in-process/cloud build), stroke
detection, booking and chatbot pages are all mobile-ready.

## Verifying a change

```powershell
# just check syntax
.\.venv\Scripts\python.exe -m py_compile responsive_ui.py app_patient_diagnostics_fixed.py `
  app_diagnostics.py general_diagnostics\app.py stroke_agent\interface.py clinical_chatbot_streamlit.py

# boot the app headlessly and check for runtime errors
.\.venv\Scripts\python.exe -c "from streamlit.testing.v1 import AppTest; at=AppTest.from_file('app_patient_diagnostics_fixed.py', default_timeout=120); at.run(); print([e.value for e in at.exception])"
```

Then narrow the browser window (or use DevTools device mode at 390×844) and
check the login screen, dashboard, Full Diagnostics, StrokeGuard and chatbot.
