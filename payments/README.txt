# IHS Payment Module — setup & go-live

## What's here
- `catalog.py`     — full service catalog (patient / doctor / partner-clinic tiers) with PKR prices
- `providers.py`   — Mock (default) and PayFast (Pakistan) with HMAC-SHA256 signature verify
- `activate.py`    — single writer that flips a Payments row to "active" (update-or-insert)
- `webhook_server.py` — standalone FastAPI receiver for the real gateway callback

## Current state
Patient-facing AI modules (Full Diagnostics / Brain Stroke / Heart Disease / Breast Cancer / Clinical Chatbot) are wired to the shared paywall.
Doctor and partner-clinic tiers are in the catalog with prices but need screens before they can be bought (next slice).

## Demo mode (no merchant account)
- In the app, when a service is admin-marked Pending/Revoked, the blocked screen shows a
  "Pay PKR X now (Demo)" button; completing the fake checkout activates it.
- The webhook server can be started locally for testing:
    .venv\Scripts\python.exe -m uvicorn payments.webhook_server:app --port 8601

## Going live with PayFast (needs client assets)
1. PayFast account + merchant dashboard (sandbox first).
2. Env vars on the host:
     PAYMENT_PROVIDER=payfast
     PAYFAST_MERCHANT_ID=...
     PAYFAST_SECURE_KEY=...
     PAYFAST_PASSPHRASE=...           (sandbox only)
     PAYMENT_BASE_URL=https://<ngrok-or-domain>
     GOOGLE_SERVICE_ACCOUNT_FILE=service_account.json
3. Run the webhook server alongside the app:
     .venv\Scripts\python.exe -m uvicorn payments.webhook_server:app --host 127.0.0.1 --port 8601
   …and expose it publicly (ngrok http 8601, or your VPS reverse proxy).
4. In PayFast dashboard: return/cancel/notify URLs -> https://<host>/payments/webhook
5. Swap the app's SERVICE_CATALOG import to pull from payments.catalog (or keep the inline one; they match).

## Test the signature path
    curl -X POST http://127.0.0.1:8601/mock/complete -H "Content-Type: application/json" ^
         -d "{\"patient_id\": \"P-1046\", \"patient_name\": \"Test\", \"service\": \"clinic_web_video\", \"amount\": 800, \"reference\": \"IHS-000001\"}"

## Open questions for the client (needed for the next slice)
1. Doctor consultation pricing + which doctor actions are paid (listing, verification, telephonic/video bundles?).
2. Clinic partner onboarding: who confirms Clinic-in-Box delivery, and who invoices corporate clients?
3. Do PHC Kiosk check-ins need per-token billing, or a flat monthly rate per PHC?
4. Which PayFast tier/account is authorized, and sandbox credentials.
5. Does the clinic want VAT/withholding tax invoices printed per transaction?

## CLIENT'S ACTUAL PAYMENT PROCESS (bank transfer + WhatsApp)

WhatsApp receipt line:  https://wa.me/923305590011  (pay & confirm via DreamSofTech)
Bank:                   Askari
A/C Title:              Smart E-Health (SMC- PVT) LTD
A/C No:                 07250200024687
IBAN:                   PK65ASCM0007450200024687

App behaviour (already coded):
- Blocked patient screens now show bank details + a unique reference and two buttons:
  1) "I have paid (PKR X)"  -> records a Payments row (status = pending) citing the reference
  2) "Upload receipt"       -> saves the receipt file and attaches it to that Payments row (for confirmation)
  3) "Send receipt on WhatsApp" -> opens wa.me with a prefilled message (patient id, service, reference, amount, receipt filename)
- Receipts are stored in uploads/payment_receipts/ and are visible to the admin under
  Admin -> Service Assignment -> "Uploaded payment receipts" (preview + download).
- Admin then verifies receipt and marks the service Active in Admin -> Service Assignment screen; the patient is unlocked.
- Demo card checkout remains inside a collapsible "Demo checkout" section, for testing only.
