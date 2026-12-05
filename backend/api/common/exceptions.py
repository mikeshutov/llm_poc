from __future__ import annotations

from http import HTTPStatus
from typing import NoReturn

from fastapi import HTTPException

from api.common.codes import NOT_IMPLEMENTED


def api_error(status_code: int | HTTPStatus, code: str, message: str) -> NoReturn:
    """Raise a consistent API error with a stable machine-readable code."""
    raise HTTPException(status_code=int(status_code), detail={"code": code, "message": message})


def not_implemented(operation: str) -> NoReturn:
    """Raise the standard scaffold response until an operation is implemented."""
    api_error(HTTPStatus.NOT_IMPLEMENTED, NOT_IMPLEMENTED, f"{operation} is not implemented")
