"""IHS payment module — provider-agnostic payment core.

Env config (see payments/README.txt):
  PAYMENT_PROVIDER   mock (default) | payfast
  PAYFAST_MERCHANT_ID
  PAYFAST_SECURE_KEY
  PAYFAST_PASSPHRASE  (optional; PayFast requires a passphrase for sandbox)
  PAYMENT_BASE_URL    public base URL (e.g. ngrok) for merchant return/callback
"""
