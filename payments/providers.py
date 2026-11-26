"""Providers — the strategy for creating checkouts and verifying callbacks.

mock     : offline demo (works without any merchant account). Instant success.
payfast  : PayFast (Pakistan). Requires merchant credentials + a public
           base URL (e.g. ngrok) for return/callback URLs.

Both providers implement:
  - create_checkout(reference, amount_pkr, buyer_name, item_name, return_path, return_abs)
  - verify_signature(payload) -> bool
  - callback_status(payload) -> str   ("success" | "failure" | "unknown")

PayFast signature scheme (per docs):
  signature = HMAC-SHA256(secure_key, sorted_urlencoded_payload_without_signature)
"""

import hashlib
import hmac
import os
import time

from .catalog import price_of

CURRENCY = "PKR"


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name, default) or "").strip()


def _sorted_urlencoded(data: dict) -> str:
    pairs = sorted((k, str(v)) for k, v in data.items() if k != "signature")
    return "&".join(f"{k}={v}" for k, v in pairs)


class BaseProvider:
    name = "base"

    def create_checkout(self, reference, amount_pkr, buyer_name, item_name,
                        return_path="/payments/return", return_abs=None):
        raise NotImplementedError

    def verify_signature(self, payload: dict) -> bool:
        raise NotImplementedError

    def callback_status(self, payload: dict) -> str:
        raise NotImplementedError


class MockProvider(BaseProvider):
    """Offline sandbox: checkout returns a fake hosted page URL on this host."""

    name = "mock"

    def create_checkout(self, reference, amount_pkr, buyer_name, item_name,
                        return_path="/payments/return", return_abs=None):
        _ = (return_path, return_abs)  # unused in demo
        token = hashlib.sha256(f"{reference}|{amount_pkr}|{time.time()}".encode()).hexdigest()
        return {
            "provider": self.name,
            "reference": reference,
            "amount": int(amount_pkr),
            "currency": CURRENCY,
            "buyer": buyer_name,
            "item": item_name,
            "action": "mock_complete",
            "token": token,
            # In a real gateway this would be the hosted checkout URL of the PSP.
            "checkout_url": f"mock://checkout?ref={reference}&token={token}",
        }

    def complete_mock(self, reference: str) -> dict:
        """Called by the demo 'pay' button — pretends the PSP called back."""
        return {
            "provider": self.name,
            "reference": reference,
            "status": "success",
            "pf_payment_id": f"MOCK-{reference}",
            "payment_amount": None,
            "signature_ok": True,
        }

    def verify_signature(self, payload: dict) -> bool:
        return bool(payload.get("reference"))

    def callback_status(self, payload: dict) -> str:
        status = str(payload.get("status", "")).lower()
        return status if status in {"success", "failure"} else "unknown"


class PayFastProvider(BaseProvider):
    """PayFast (Pakistan).

    Env:
      PAYFAST_MERCHANT_ID
      PAYFAST_SECURE_KEY
      PAYFAST_PASSPHRASE   (sandbox only)
      PAYMENT_BASE_URL     e.g. https://xyz.ngrok-free.app
    """

    name = "payfast"
    SANDBOX_ENDPOINT = "https://sandbox.payfast.pk/Engine/Pay"
    LIVE_ENDPOINT = "https://www.payfast.pk/Engine/Pay"

    def __init__(self):
        self.merchant_id = _env("PAYFAST_MERCHANT_ID")
        self.secure_key = _env("PAYFAST_SECURE_KEY")
        self.passphrase = _env("PAYFAST_PASSPHRASE")
        self.base_url = _env("PAYMENT_BASE_URL").rstrip("/")
        self.sandbox = _env("PAYFAST_SANDBOX", "1") not in {"0", "false", "no"}

    def ready(self) -> bool:
        return bool(self.merchant_id and self.secure_key and self.base_url)

    def create_checkout(self, reference, amount_pkr, buyer_name, item_name,
                        return_path="/payments/return", return_abs=None):
        if not self.ready():
            raise RuntimeError(
                "PayFast is not configured. Set PAYFAST_MERCHANT_ID, "
                "PAYFAST_SECURE_KEY and PAYMENT_BASE_URL (e.g. an ngrok URL)."
            )
        base = return_abs or f"{self.base_url}{return_path}"
        payload = {
            "merchant_id": self.merchant_id,
            "return_url": base,
            "cancel_url": f"{self.base_url}/payments/cancel",
            "notify_url": f"{self.base_url}/payments/webhook",
            "item_name": item_name,
            "amount": f"{int(amount_pkr):.2f}",
            "number": reference,
            "email_address": _env("PAYFAST_BUYER_EMAIL", "patient@example.com"),
            "buyer_name": buyer_name,
            "tx_date": time.strftime("%Y-%m-%d", time.localtime()),
        }
        payload["signature"] = hmac.new(
            self.secure_key.encode(), _sorted_urlencoded(payload).encode(), hashlib.sha256
        ).hexdigest()
        return {
            "provider": self.name,
            "reference": reference,
            "amount": int(amount_pkr),
            "action": "post_form",
            "checkout_url": self.SANDBOX_ENDPOINT if self.sandbox else self.LIVE_ENDPOINT,
            "fields": payload,
        }

    def verify_signature(self, payload: dict) -> bool:
        if not self.secure_key:
            return False
        incoming = str(payload.get("signature", ""))
        rebuilt = hmac.new(
            self.secure_key.encode(), _sorted_urlencoded(payload).encode(), hashlib.sha256
        ).hexdigest()
        return hmac.compare_digest(incoming, rebuilt)

    def callback_status(self, payload: dict) -> str:
        status = str(payload.get("status", "")).lower()
        if status == "success":
            return "success"
        return "failure"


def get_provider(name: str | None = None) -> BaseProvider:
    name = (name or _env("PAYMENT_PROVIDER", "mock")).lower()
    if name == "payfast":
        return PayFastProvider()
    return MockProvider()


def make_reference(prefix: str = "IHS") -> str:
    return f"{prefix}-{int(time.time() * 1000) % 1_000_000_000:09d}"


def validate_callback_payload(payload: dict) -> dict:
    """Normalize a gateway callback to a single dict the app can act on."""
    provider = get_provider()
    return {
        "provider": provider.name,
        "reference": str(payload.get("reference") or payload.get("number") or payload.get("pf_payment_id") or ""),
        "status": provider.callback_status(payload),
        "signature_ok": provider.verify_signature(payload),
        "raw": payload,
    }
