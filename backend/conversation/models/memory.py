from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID

from conversation.models.messages import ConversationMessage


@dataclass(frozen=False)
class ConversationMemory:
    conversation_id: UUID
    summary: str
    last_used_date: str
    relevance_score: float
    matched_roundtrip_id: UUID | None = None
    matched_message_id: UUID | None = None


@dataclass(frozen=False)
class RoundtripMemory:
    conversation_id: UUID
    roundtrip_id: UUID
    message_index: int
    roundtrip_summary: str
    created_at: str
    relevance_score: float
    messages: list[ConversationMessage] = field(default_factory=list)
    matched_message_id: UUID | None = None
