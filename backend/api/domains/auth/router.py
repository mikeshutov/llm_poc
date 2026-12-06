import base64
import hashlib
import hmac
import json
import os
import time

from fastapi import APIRouter, Depends
from api.dependencies import require_dev_auth_enabled
from api.domains.auth.schemas import DevProfile, DevSession, DevSessionRequest
from personalization.profile.repository.repo_factory import get_user_profile_repo

router = APIRouter(prefix="/api/v1/dev", tags=["Auth"], dependencies=[Depends(require_dev_auth_enabled)])

@router.get("/profiles", response_model=list[DevProfile], summary="List development profiles", description="Development-only profile selection; unavailable unless DEV_AUTH_ENABLED=true.")
def profiles() -> list[DevProfile]:
    stored_profiles = get_user_profile_repo().list_profiles(limit=100)
    profiles_by_id = {
        profile.user_id: DevProfile(
            user_id=profile.user_id,
            display_name=profile.display_name or profile.user_id,
        )
        for profile in stored_profiles
        if profile.user_id
    }

    configured_profiles = [
        value.strip()
        for value in os.getenv("DEV_AUTH_PROFILES", "").split(",")
        if value.strip()
    ]
    for user_id in configured_profiles:
        profiles_by_id.setdefault(user_id, DevProfile(user_id=user_id, display_name=user_id))

    if not profiles_by_id:
        profiles_by_id["dev-user"] = DevProfile(user_id="dev-user", display_name="dev-user")

    return sorted(profiles_by_id.values(), key=lambda profile: (profile.display_name or profile.user_id).casefold())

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
