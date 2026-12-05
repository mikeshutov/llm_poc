from typing import Literal
from uuid import UUID

from pydantic import BaseModel


class Asset(BaseModel):
    asset_id: UUID
    filename: str
    content_type: str | None = None
    size_bytes: int | None = None
    status: Literal["pending", "ready", "failed", "deleted"]
