import base64
import hashlib
import hmac
import json
import os
import time

from fastapi import APIRouter, Depends
from api.dependencies import require_dev_auth_enabled
from api.domains.auth.schemas import DevProfile, DevSession, DevSessionRequest

router = APIRouter(prefix="/api/v1/dev", tags=["Auth"], dependencies=[Depends(require_dev_auth_enabled)])

@router.get("/profiles", response_model=list[DevProfile], summary="List development profiles", description="Development-only profile selection; unavailable unless DEV_AUTH_ENABLED=true.")
def profiles() -> list[DevProfile]:
    user_ids = [value.strip() for value in os.getenv("DEV_AUTH_PROFILES", "dev-user").split(",") if value.strip()]
    return [DevProfile(user_id=user_id, display_name=user_id) for user_id in user_ids]

@router.post("/sessions", response_model=DevSession, summary="Issue development session", description="Development-only temporary JWT issuance; unavailable unless DEV_AUTH_ENABLED=true.")
def sessions(request: DevSessionRequest) -> DevSession:
    secret = os.getenv("API_JWT_SECRET")
    if not secret:
        raise RuntimeError("API_JWT_SECRET is not configured")

    def encode(value: bytes) -> str:
        return base64.urlsafe_b64encode(value).rstrip(b"=").decode()

    header = encode(b'{"alg":"HS256","typ":"JWT"}')
    payload = encode(json.dumps({"sub": request.user_id, "exp": int(time.time()) + 86_400}).encode())
    signature = hmac.new(secret.encode(), f"{header}.{payload}".encode(), hashlib.sha256).digest()
    return DevSession(access_token=f"{header}.{payload}.{encode(signature)}", expires_in=86_400)
