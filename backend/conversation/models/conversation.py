from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from uuid import UUID

from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus
from pydantic import BaseModel, ConfigDict, Field

from personalization.tone.models import TonePreferences


class ConversationMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sources: list[str] = Field(default_factory=list)
    source_conversation_id: UUID | None = None
    source_roundtrip_id: UUID | None = None
    source_message_index: int | None = None


@dataclass(frozen=False)
class Conversation:
    id: UUID
    user_id: str
    title: Optional[str]
    created_at: str
    metadata: ConversationMetadata
    tone_state: TonePreferences
    summary: str = ""
    summary_embedding: Optional[list[float]] = None
    updated_at: str = ""
    model_provider: str | None = None
    model: str | None = None
    status: AgentLifecycleStatus = AgentLifecycleStatus.COMPLETED

    def __post_init__(self) -> None:
        self.metadata = ConversationMetadata.model_validate(self.metadata)
        self.tone_state = TonePreferences.model_validate(self.tone_state)
