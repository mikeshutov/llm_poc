from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


class Conversation(BaseModel):
    conversation_id: UUID
    user_id: str
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ConversationCreate(BaseModel):
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationUpdate(BaseModel):
    title: str | None = None
    metadata: dict[str, Any] | None = None


class Message(BaseModel):
    message_id: UUID
    roundtrip_id: UUID | None = None
    conversation_id: UUID
    role: Literal["user", "assistant", "system", "tool"]
    content: str
    created_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    payload: dict[str, Any] = Field(default_factory=dict)


class ModelConfig(BaseModel):
    provider: str | None = None
    model: str | None = None
    inherited: bool = False

    @model_validator(mode="after")
    def validate_model_pair(self) -> "ModelConfig":
        if (self.provider is None) != (self.model is None):
            raise ValueError("provider and model must be supplied together")
        return self
