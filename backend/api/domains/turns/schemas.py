from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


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
    created_at: str | None = None
    completed_at: str | None = None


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
