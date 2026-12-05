from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from http import HTTPStatus
from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer



bearer_scheme = HTTPBearer(auto_error=False)


def _decode_part(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def get_current_user_id(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=HTTPStatus.UNAUTHORIZED, detail="Bearer token required")
    secret = os.getenv("API_JWT_SECRET")
    if not secret:
        raise HTTPException(status_code=HTTPStatus.SERVICE_UNAVAILABLE, detail="JWT authentication is not configured")
    try:
        encoded_header, encoded_payload, encoded_signature = credentials.credentials.split(".")
        header = json.loads(_decode_part(encoded_header))
        payload = json.loads(_decode_part(encoded_payload))
        if header.get("alg") != "HS256" or header.get("typ", "JWT") != "JWT":
            raise ValueError("unsupported token")
        expected = hmac.new(secret.encode(), f"{encoded_header}.{encoded_payload}".encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(expected, _decode_part(encoded_signature)) or not payload.get("sub"):
            raise ValueError("invalid token")
        return str(payload["sub"])
    except (ValueError, KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(status_code=HTTPStatus.UNAUTHORIZED, detail="Invalid bearer token")


def require_dev_auth_enabled() -> None:
    if os.getenv("DEV_AUTH_ENABLED", "false").lower() not in {"1", "true", "yes", "on"}:
        raise HTTPException(status_code=HTTPStatus.NOT_FOUND, detail="Not found")
