from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from api.domains.conversations.schemas import Conversation, Message


class TurnCreate(BaseModel):
    query: str = Field(min_length=1)
    asset_ids: list[UUID] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TurnUsageSummary(BaseModel):
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    total_latency_ms: int = 0
    computed_input_cost: str = "0"
    computed_output_cost: str = "0"
    computed_total_cost: str = "0"


class Turn(BaseModel):
    turn_id: UUID
    conversation_id: UUID
    status: Literal["queued", "running", "waiting_for_input", "paused", "completed", "failed", "cancelled"]
    answer: str | None = None
    result_blocks: list[dict[str, Any]] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)
    next_question: str | None = None
    provider: str | None = None
    model: str | None = None
    duration_ms: int | None = None
    usage: TurnUsageSummary | None = None
    created_at: str | None = None
    completed_at: str | None = None


class ReplayState(BaseModel):
    conversation: Conversation
    messages: list[Message] = Field(default_factory=list)
    prompt: str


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
