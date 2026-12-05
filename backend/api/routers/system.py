from fastapi import APIRouter
from api.common.exceptions import not_implemented

router = APIRouter(prefix="/api/v1", tags=["System"])

@router.get("/ready", summary="Dependency readiness", description="Reports whether service dependencies are ready.")
def ready() -> None:
    not_implemented("Dependency readiness")
