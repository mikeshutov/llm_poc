from __future__ import annotations

from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field


class ErrorResponse(BaseModel):
    detail: str
    code: str = "api_error"


class PaginationParams(BaseModel):
    limit: int = Field(default=10, ge=1, le=100)
    before: str | None = None
    after: str | None = None


ItemT = TypeVar("ItemT")


class Page(BaseModel, Generic[ItemT]):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    items: list[ItemT]
    next_cursor: str | None = None
    previous_cursor: str | None = None
    has_more: bool = False


class EmptyResponse(BaseModel):
    status: str = "ok"
