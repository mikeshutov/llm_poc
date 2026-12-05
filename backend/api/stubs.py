from __future__ import annotations

from typing import NoReturn

from fastapi import HTTPException


def not_implemented(operation: str) -> NoReturn:
    raise HTTPException(
        status_code=501,
        detail={"code": "not_implemented", "message": f"{operation} is not implemented"},
    )
