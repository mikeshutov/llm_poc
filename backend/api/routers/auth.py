from fastapi import APIRouter, Depends
from api.dependencies import require_dev_auth_enabled
from api.schemas.domains import DevProfile, DevSession, DevSessionRequest
from api.common.exceptions import not_implemented

router = APIRouter(prefix="/api/v1/dev", tags=["Auth"], dependencies=[Depends(require_dev_auth_enabled)])

@router.get("/profiles", response_model=list[DevProfile], summary="List development profiles", description="Development-only profile selection; unavailable unless DEV_AUTH_ENABLED=true.")
def profiles() -> None:
    not_implemented("Development profiles")

@router.post("/sessions", response_model=DevSession, summary="Issue development session", description="Development-only temporary JWT issuance; unavailable unless DEV_AUTH_ENABLED=true.")
def sessions(request: DevSessionRequest) -> None:
    not_implemented("Development session")
