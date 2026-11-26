"""Standalone webhook server (real gateway callback sink).

Run locally:
  set PAYMENT_PROVIDER=payfast
  set PAYFAST_MERCHANT_ID=...
  set PAYFAST_SECURE_KEY=...
  set PAYMENT_BASE_URL=https://<ngrok-id>.ngrok-free.app
  uvicorn payments.webhook_server:app --host 127.0.0.1 --port 8601

Then point your ngrok tunnel at port 8601 and give the same URL to the app.

In mock mode (default) it still verifies signatures the same way so the rest
of the flow is exercised end to end.
"""

from __future__ import annotations

import os
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import activate
from .providers import get_provider, make_reference

app = FastAPI(title="IHS Payment Webhook")
provider = get_provider()


@app.get("/health")
def health():
    return {"ok": True, "provider": provider.name}


@app.post("/webhook")
async def webhook(request: Request, reference: Optional[str] = None,
                   patient_id: Optional[str] = None,
                   patient_name: Optional[str] = None,
                   service: Optional[str] = None,
                   amount: Optional[str] = None):
    # PayFast sends form-encoded; mock sends JSON. Support both.
    try:
        payload = dict(await request.form())
    except Exception:
        try:
            payload = await request.json()
        except Exception:
            payload = {}

    # Normalize across provider payload shapes
    payload.setdefault("reference", reference or payload.get("number") or payload.get("pf_payment_id"))
    payload.setdefault("patient_id", patient_id or payload.get("client_id"))
    payload.setdefault("service", service)
    payload.setdefault("amount", amount)

    if not payload.get("reference"):
        payload["reference"] = make_reference()

    sig_ok = provider.verify_signature(payload)
    status = provider.callback_status(payload)

    if not sig_ok:
        return JSONResponse({"ok": False, "error": "bad signature"}, status_code=400)
    if status != "success":
        return JSONResponse({"ok": True, "activated": False, "status": status})

    ok = activate.activate_service(
        patient_id=payload.get("patient_id") or "UNKNOWN",
        patient_name=patient_name or payload.get("buyer_name") or "Patient",
        service=payload.get("service") or "clinic_web_video",
        amount=payload.get("amount") or payload.get("payment_amount") or "",
        payment_reference=payload.get("reference"),
        verified_by="gateway",
    )
    return JSONResponse({"ok": True, "activated": ok, "reference": payload["reference"]})


@app.post("/mock/complete")
async def mock_complete(payload: dict):
    """Demo-only: simulate the PSP calling back after user 'paid' in-app."""
    if provider.name != "mock":
        return JSONResponse({"ok": False, "error": "mock only"}, status_code=400)
    ok = activate.activate_service(
        patient_id=str(payload.get("patient_id", "UNKNOWN")),
        patient_name=str(payload.get("patient_name", "")),
        service=str(payload.get("service", "")),
        amount=str(payload.get("amount", "")),
        payment_reference=str(payload.get("reference") or make_reference()),
        verified_by="mock-gateway",
    )
    return {"ok": True, "activated": ok}
