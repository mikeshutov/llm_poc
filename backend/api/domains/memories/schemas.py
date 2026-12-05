from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class Memory(BaseModel):
    memory_id: UUID
    content: str
    conversation_id: UUID | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
