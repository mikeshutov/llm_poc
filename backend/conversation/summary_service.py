from __future__ import annotations

from uuid import UUID

from conversation.conversation import generate_conversation_summary
from conversation.models.roundtrips import ConversationRoundtrip
from conversation.repository.repo_factory import get_conversation_repo
from llm.clients.embeddings import embed_text


def _update_top_level_conversation_summary(
    conversation_id: str,
    *,
    previous_summary: str,
    unsummarized_roundtrips: list[ConversationRoundtrip],
    model: str | None = None,
    provider: str | None = None,
    roundtrip_id: str | None = None,
    user_id: str | None = None,
) -> None:
    if not previous_summary and not unsummarized_roundtrips:
        return

    conversation_repository = get_conversation_repo()
    if unsummarized_roundtrips:
        top_level_summary = generate_conversation_summary(
            unsummarized_roundtrips,
            previous_summary=previous_summary or None,
            model=model,
            provider=provider,
            conversation_id=conversation_id,
            roundtrip_id=roundtrip_id,
            user_id=user_id,
        )
        summary_text = top_level_summary.conversation_summary.strip()
    else:
        summary_text = previous_summary.strip()
    summary_embedding = embed_text(summary_text) if summary_text else None
    conversation_repository.update_conversation(
        UUID(conversation_id),
        summary=summary_text,
        summary_embedding=summary_embedding,
    )


def update_conversation_summary(
    conversation_id: str,
    *,
    model: str | None = None,
    provider: str | None = None,
    roundtrip_id: str | None = None,
    user_id: str | None = None,
) -> None:
    conversation_repository = get_conversation_repo()
    conversation = conversation_repository.get_conversation(UUID(conversation_id))
    if conversation is None:
        return
    latest_roundtrips = conversation_repository.list_roundtrips(
        [UUID(conversation_id)],
        limit=1,
        newest_first=True,
    )
    _update_top_level_conversation_summary(
        conversation_id,
        previous_summary=conversation.summary or "",
        unsummarized_roundtrips=latest_roundtrips,
        model=model,
        provider=provider,
        roundtrip_id=roundtrip_id,
        user_id=user_id,
    )
