from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from uuid import UUID


class ConversationMessageKind(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    SYNTHESIS = "synthesis"


class ConversationMessageVisibility(StrEnum):
    VISIBLE = "visible"
    INTERNAL = "internal"


@dataclass(frozen=True)
class ConversationMessage:
    id: UUID
    roundtrip_id: UUID
    conversation_id: UUID
    message_index: int
    sequence: int
    kind: str
    visibility: str
    role: str
    content: str
    payload: dict[str, Any]
    metadata: dict[str, Any]
    parent_message_id: UUID | None
    created_at: str
    embedding: list[float] | None = None
    is_subagent: bool = False
    subagent_name: str | None = None
    visible_evidence_ids: list[str] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", dict(self.payload) if isinstance(self.payload, dict) else {})
        object.__setattr__(self, "metadata", dict(self.metadata) if isinstance(self.metadata, dict) else {})
        if self.embedding is not None:
            if hasattr(self.embedding, "to_list"):
                object.__setattr__(self, "embedding", self.embedding.to_list())
            elif hasattr(self.embedding, "tolist"):
                object.__setattr__(self, "embedding", self.embedding.tolist())
