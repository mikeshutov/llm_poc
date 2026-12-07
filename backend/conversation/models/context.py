from __future__ import annotations

from pydantic import BaseModel, Field

from conversation.models.messages import ConversationMessage


class ConversationContext(BaseModel):
    conversation_summary: str = ""
    latest_conversation_summary: str = ""
    related_evidence_ids: list[str] = Field(default_factory=list)
    # The ordered persistence message type is retained so callers can move
    # between repository, context, and replay views without adapters. Internal
    # tool messages are filtered by the prompt or API projection layer as needed.
    messages: list[ConversationMessage] = Field(default_factory=list)


ConversationContext.model_rebuild()
