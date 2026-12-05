from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import HTTPException


def not_found(resource: str) -> HTTPException:
    return HTTPException(status_code=404, detail=f"{resource} not found")


def page(items: list[Any], limit: int) -> dict[str, Any]:
    has_more = len(items) > limit
    visible_items = items[:limit]
    return {
        "items": visible_items,
        "next_cursor": None,
        "previous_cursor": None,
        "has_more": has_more,
    }


def iso(value: Any) -> str | None:
    if value is None:
        return None
    return value.isoformat() if isinstance(value, datetime) else str(value)
