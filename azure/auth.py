"""Constant-time Bearer token authentication helper for Azure Container Apps."""

import hmac
from typing import Optional

MIN_TOKEN_LEN = 16


def is_configured(expected_token: Optional[str]) -> bool:
    """Fail-closed check: require a non-empty token of at least MIN_TOKEN_LEN chars."""
    return bool(expected_token and len(expected_token.strip()) >= MIN_TOKEN_LEN)


def verify_bearer(auth_header: Optional[str], expected_token: Optional[str]) -> bool:
    """Verify an HTTP Authorization: Bearer <token> header in constant time."""
    if not is_configured(expected_token) or not auth_header:
        return False
    parts = auth_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    provided = parts[1].strip()
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected_token.strip().encode("utf-8"))
