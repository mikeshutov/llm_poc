from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class SkillDefinition(BaseModel):
    name: str
    version: int = 1
    description: str = ""
    instructions: str
    is_active: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name", "description", "instructions", mode="before")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        return value.strip() if isinstance(value, str) else value

    @field_validator("name", "instructions")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value:
            raise ValueError("value must not be blank")
        return value

    @field_validator("version")
    @classmethod
    def validate_version(cls, value: int) -> int:
        if value < 1:
            raise ValueError("version must be positive")
        return value

    @property
    def embedding_text(self) -> str:
        """Use the curated name and description as the semantic retrieval text."""
        return " - ".join(part for part in (self.name, self.description) if part)


class Skill(SkillDefinition):
    id: UUID
    created_at: datetime | None = None
    updated_at: datetime | None = None
