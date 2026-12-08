from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Optional
from uuid import UUID


class ConversationRoundtripStatus(StrEnum):
    PENDING = "pending"
    WAITING_FOR_INPUT = "waiting_for_input"
    COMPLETED = "completed"


@dataclass(frozen=False)
class ConversationRoundtrip:
    id: UUID
    conversation_id: UUID
    message_index: int
    roundtrip_summary: Optional[str] = None
    roundtrip_summary_embedding: Optional[list[float]] = None
    created_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    model_provider: str | None = None
    model: str | None = None
    status: ConversationRoundtripStatus = ConversationRoundtripStatus.PENDING

    def __post_init__(self) -> None:
        self.metadata = dict(self.metadata) if isinstance(self.metadata, dict) else {}
        self.status = ConversationRoundtripStatus(self.status)


@dataclass(frozen=False)
class RoundtripFeedback:
    id: UUID
    roundtrip_id: UUID
    met_expectation: bool
    reason: Optional[str]
    expected_answer: Optional[str]
    created_at: str
    model: Optional[str] = None


@dataclass(frozen=False)
class ConversationSummary:
    id: UUID
    conversation_id: UUID
    summary: str
    message_index_cutoff: int
    created_at: str
