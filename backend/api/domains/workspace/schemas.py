from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class WorkspaceFile(BaseModel):
    file_id: UUID
    path: str
    content: str | None = None
    updated_at: datetime | None = None


class WorkspaceFileCreate(BaseModel):
    path: str = Field(min_length=1)
    content: str = ""


class WorkspaceFileUpdate(BaseModel):
    content: str
