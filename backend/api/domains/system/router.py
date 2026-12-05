from fastapi import APIRouter
from db.connection import get_connection

router = APIRouter(prefix="/api/v1", tags=["System"])

@router.get("/ready", summary="Dependency readiness", description="Reports whether service dependencies are ready.")
def ready() -> dict:
    dependencies: dict[str, str] = {}
    try:
        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
        dependencies["database"] = "ready"
    except Exception as exc:
        dependencies["database"] = f"unavailable: {exc.__class__.__name__}"

    ready_state = all(value == "ready" for value in dependencies.values())
    return {"status": "ready" if ready_state else "degraded", "dependencies": dependencies}
