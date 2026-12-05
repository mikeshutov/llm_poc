from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class DevProfile(BaseModel):
    user_id: str
    display_name: str | None = None


class DevSessionRequest(BaseModel):
    user_id: str = Field(min_length=1)


class DevSession(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class UserProfile(BaseModel):
    user_id: str
    display_name: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    preferences: dict[str, Any] = Field(default_factory=dict)


class UserProfileUpdate(BaseModel):
    display_name: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    preferences: dict[str, Any] | None = None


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
    conversation_id: UUID
    role: Literal["user", "assistant", "system", "tool"]
    content: str
    created_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TurnCreate(BaseModel):
    query: str = Field(min_length=1)
    asset_ids: list[UUID] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Turn(BaseModel):
    turn_id: UUID
    conversation_id: UUID
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    answer: str | None = None
    result_blocks: list[dict[str, Any]] = Field(default_factory=list)
    next_question: str | None = None
    created_at: datetime | None = None
    completed_at: datetime | None = None


class Source(BaseModel):
    source_id: str
    title: str | None = None
    url: str | None = None
    excerpt: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Question(BaseModel):
    question_id: UUID
    turn_id: UUID
    question: str
    status: Literal["pending", "answered", "cancelled"]


class QuestionAnswer(BaseModel):
    answer: str = Field(min_length=1)


class Feedback(BaseModel):
    turn_id: UUID
    rating: Literal[-1, 1]
    comment: str | None = None


class FeedbackCreate(BaseModel):
    rating: Literal[-1, 1]
    comment: str | None = None


class ModelConfig(BaseModel):
    provider: str | None = None
    model: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    overrides: dict[str, Any] = Field(default_factory=dict)


class Asset(BaseModel):
    asset_id: UUID
    filename: str
    content_type: str | None = None
    size_bytes: int | None = None
    status: Literal["pending", "ready", "failed", "deleted"]


class Agent(BaseModel):
    agent_id: UUID
    name: str
    description: str | None = None
    configuration: dict[str, Any] = Field(default_factory=dict)


class AgentCreate(BaseModel):
    name: str = Field(min_length=1)
    description: str | None = None
    configuration: dict[str, Any] = Field(default_factory=dict)


class AgentUpdate(AgentCreate):
    pass


class Memory(BaseModel):
    memory_id: UUID
    content: str
    conversation_id: UUID | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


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
