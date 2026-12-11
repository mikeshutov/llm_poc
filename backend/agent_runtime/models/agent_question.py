"""Durable user questions, owned by executions rather than their snapshots."""
from datetime import datetime
from enum import StrEnum
from typing import Annotated
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


class AgentQuestionStatus(StrEnum):
    PENDING = "pending"
    ANSWERED = "answered"
    PROCESSED = "processed"
    CANCELLED = "cancelled"


QuestionText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
QUESTION_TOOL_NAME = "ask_questions"
QUESTION_TOOL_ANSWERED_STATUS = "answered"


class AgentQuestionRequest(BaseModel):
    question: QuestionText
    choices: list[QuestionText] | None = Field(default=None, min_length=1)
    allow_other: bool = Field(
        default=False,
        description="Allow the user to choose Other and provide a custom free-text answer.",
    )


class AgentQuestionAnswer(BaseModel):
    question_id: UUID
    question: QuestionText
    answer: QuestionText


class AgentQuestionUpdate(BaseModel):
    question_id: UUID
    status: AgentQuestionStatus | None = None
    answer: QuestionText | None = None
    answer_message_id: UUID | None = None
    answered_at: datetime | None = None


class AgentQuestionToolResult(BaseModel):
    questions: list["AgentQuestion"]


class AgentQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    agent_state_id: UUID
    question: QuestionText
    choices: list[QuestionText] | None = Field(default=None, min_length=1)
    allow_other: bool = False
    status: AgentQuestionStatus = AgentQuestionStatus.PENDING
    answer: QuestionText | None = None
    answer_message_id: UUID | None = None
    created_at: datetime | None = None
    answered_at: datetime | None = None

    @model_validator(mode="after")
    def validate_answer_state(self) -> "AgentQuestion":
        if self.status in {AgentQuestionStatus.ANSWERED, AgentQuestionStatus.PROCESSED}:
            if self.answer is None or self.answered_at is None:
                raise ValueError("Answered questions require an answer and answered_at.")
        elif any(value is not None for value in (self.answer, self.answer_message_id, self.answered_at)):
            raise ValueError("Only answered questions may contain an answer.")
        return self


AgentQuestionToolResult.model_rebuild()
