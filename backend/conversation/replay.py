from __future__ import annotations

from uuid import UUID

from conversation.constants import SOURCE_REPLAY
from conversation.models.conversation import ConversationMetadata
from conversation.models.messages import ConversationMessageKind
from conversation.models.roundtrips import ConversationRoundtripStatus
from conversation.models.replay import PopulatedReplayConversation, PreparedReplayConversation
from conversation.repository.repo_factory import get_conversation_repo, get_message_repo


def _resolve_replay_source(
    roundtrip_id: str | UUID,
    *,
    user_id: str | None = None,
):
    repo = get_conversation_repo()
    message_repo = get_message_repo()
    parsed_roundtrip_id = UUID(str(roundtrip_id))
    source_roundtrip = repo.get_roundtrip(parsed_roundtrip_id)
    if source_roundtrip is None:
        raise ValueError(f"Roundtrip {parsed_roundtrip_id} was not found.")

    source_conversation = repo.get_conversation(source_roundtrip.conversation_id)
    if source_conversation is None:
        raise ValueError(f"Conversation {source_roundtrip.conversation_id} was not found.")
    if user_id is not None and user_id != source_conversation.user_id:
        raise ValueError(
            f"Roundtrip {parsed_roundtrip_id} belongs to user {source_conversation.user_id}, not {user_id}"
        )
    return repo, source_roundtrip, source_conversation


def prepare_replay(roundtrip_id: str | UUID, user_id: str) -> PreparedReplayConversation:
    repo, source_roundtrip, source_conversation = _resolve_replay_source(roundtrip_id, user_id=user_id)
    message_repo = get_message_repo()

    new_conversation = repo.create_conversation(
        user_id=user_id,
        metadata=ConversationMetadata(
            sources=[SOURCE_REPLAY],
            source_conversation_id=source_conversation.id,
            source_roundtrip_id=source_roundtrip.id,
            source_message_index=source_roundtrip.message_index,
        ),
    )

    if source_conversation.tone_state:
        repo.update_tone_state(new_conversation.id, source_conversation.tone_state)

    source_title = (source_conversation.title or "").strip()
    if source_title:
        replay_title = source_title if source_title.endswith("(Replay)") else f"{source_title} (Replay)"
        repo.set_conversation_title(str(new_conversation.id), replay_title)

    return PreparedReplayConversation(
        conversation_id=str(new_conversation.id),
        source_roundtrip_id=str(source_roundtrip.id),
        source_conversation_id=str(source_roundtrip.conversation_id),
        source_message_index=source_roundtrip.message_index,
        user_prompt=next(
            (message.content for message in message_repo.list_messages(source_roundtrip.id, include_internal=False)
             if message.kind == ConversationMessageKind.USER),
            "",
        ),
    )


def execute_replay(
    prepared_replay: PreparedReplayConversation,
) -> PopulatedReplayConversation:
    repo = get_conversation_repo()
    message_repo = get_message_repo()
    parsed_conversation_id = UUID(prepared_replay.conversation_id)
    source_conversation_id = UUID(prepared_replay.source_conversation_id)

    history_cutoff = prepared_replay.source_message_index - 1
    source_roundtrips = (
        repo.list_roundtrips(
            source_conversation_id,
            limit=None,
            through_message_index=history_cutoff,
            status=ConversationRoundtripStatus.COMPLETED,
        )
        if history_cutoff >= 0
        else []
    )

    # A replay conversation is a materialized snapshot of the source prefix.
    # Reconcile that prefix before copying so destinations created by the old
    # replay implementation cannot contribute stale or duplicated turns.
    expected_source_indices = {roundtrip.message_index for roundtrip in source_roundtrips}
    expected_destination_indices = {
        *expected_source_indices,
        prepared_replay.source_message_index,
    }
    existing_roundtrips = repo.list_roundtrips(
        parsed_conversation_id,
        limit=1000,
        newest_first=False,
    )
    retained_indices: set[int] = set()
    for existing_roundtrip in existing_roundtrips:
        if (
            existing_roundtrip.message_index not in expected_destination_indices
            or existing_roundtrip.message_index in retained_indices
        ):
            repo.delete_roundtrip(existing_roundtrip.id)
            continue
        retained_indices.add(existing_roundtrip.message_index)

    # Retries can enter this function more than once for the same prepared
    # replay. The destination is replay-only, so a matching
    # message index means that historical roundtrip has already been copied.
    existing_roundtrips = repo.list_roundtrips(
        parsed_conversation_id,
        limit=1000,
        newest_first=False,
    )
    existing_message_indices = {roundtrip.message_index for roundtrip in existing_roundtrips}

    roundtrip_id_map: dict[UUID, UUID] = {}
    copied_source_indices: set[int] = set()
    for historical_roundtrip in source_roundtrips:
        if (
            historical_roundtrip.message_index in existing_message_indices
            or historical_roundtrip.message_index in copied_source_indices
        ):
            continue
        copied_roundtrip = repo.copy_roundtrip_to_conversation(parsed_conversation_id, historical_roundtrip)
        roundtrip_id_map[historical_roundtrip.id] = copied_roundtrip.id
        copied_source_indices.add(historical_roundtrip.message_index)

    # Summary generation is an optional LLM operation. Replay must still be
    # available when that service is unconfigured or temporarily unavailable;
    # the copied roundtrips provide the complete bounded history for the next
    # turn and summaries can be generated later by a normal conversation flow.
    return PopulatedReplayConversation(
        conversation_id=str(parsed_conversation_id),
        user_prompt=prepared_replay.user_prompt,
    )


def replay_target_completed(
    prepared_replay: PreparedReplayConversation,
) -> bool:
    """Return whether the selected source turn already ran in the replay.

    Replay execution is deliberately idempotent.  Checking the replay turn's
    persisted boundary, rather than comparing rendered prompt text, prevents
    retries from executing the same target turn twice while still
    preserving legitimate repeated user prompts.
    """
    repo = get_conversation_repo()
    message_repo = get_message_repo()
    conversation_id = UUID(prepared_replay.conversation_id)
    for roundtrip in repo.list_roundtrips(
        conversation_id,
        limit=1000,
        newest_first=False,
    ):
        if (
            roundtrip.message_index != prepared_replay.source_message_index
            or roundtrip.status != ConversationRoundtripStatus.COMPLETED
        ):
            continue
        if any(
            message.kind == ConversationMessageKind.USER
            for message in message_repo.list_messages(roundtrip.id, include_internal=False)
        ):
            return True
    return False
