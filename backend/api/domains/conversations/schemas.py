from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator
from conversation.models.roundtrips import ConversationRoundtripStatus


class Conversation(BaseModel):
    conversation_id: UUID
    user_id: str
    title: str | None = None
    summary: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None
    model_provider: str | None = None
    model: str | None = None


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


class RoundtripMessages(BaseModel):
    """The user request and assistant response belonging to one roundtrip."""

    roundtrip_id: UUID
    conversation_id: UUID
    status: ConversationRoundtripStatus
    user_request: Message | None = None
    assistant_response: Message | None = None


class ConversationMessagesPage(BaseModel):
    """Roundtrips plus the conversation metadata needed to render them."""

    conversation: Conversation
    items: list[RoundtripMessages]
    next_cursor: str | None = None
    previous_cursor: str | None = None
    has_more: bool = False


class ModelConfig(BaseModel):
    provider: str | None = None
    model: str | None = None
    inherited: bool = False

    @model_validator(mode="after")
    def validate_model_pair(self) -> "ModelConfig":
        if (self.provider is None) != (self.model is None):
            raise ValueError("provider and model must be supplied together")
        return self
