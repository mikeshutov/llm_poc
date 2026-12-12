import json
from uuid import UUID

from conversation.models.context import ConversationContext
from conversation.models.messages import ConversationMessage, ConversationMessageKind, ConversationMessageVisibility
from common.config import UTF8_ENCODING
from conversation.repository.repo_factory import get_conversation_repo, get_message_repo
from common.data import bounded_json_value
from agent_runtime.compaction import filter_evidence

MAX_CONTEXT_MESSAGES = 120
MAX_CONTEXT_BYTES = 120_000


def _project_context_message(message: ConversationMessage) -> dict:
    kind = message.kind
    visibility = message.visibility
    is_tool_message = kind in {ConversationMessageKind.TOOL_CALL, ConversationMessageKind.TOOL_RESULT}
    if message.is_subagent:
        return {}
    if visibility != ConversationMessageVisibility.VISIBLE and not is_tool_message:
        return {}
    if is_tool_message:
        payload = dict(message.payload or {})
        if kind == ConversationMessageKind.TOOL_RESULT:
            payload = filter_evidence(
                payload, None if message.visible_evidence_ids is None else set(message.visible_evidence_ids),
            )
        output = payload.pop("output_payload", None)
        if kind == ConversationMessageKind.TOOL_RESULT and isinstance(output, dict):
            payload["result"] = output.get("result")
    else:
        payload = {
            key: message.payload.get(key)
            for key in ("next_question", "used_evidence_ids")
            if key in message.payload
        }
    return {
        "id": message.id,
        "roundtrip_id": message.roundtrip_id,
        "conversation_id": message.conversation_id,
        "message_index": message.message_index,
        "sequence": message.sequence,
        "kind": message.kind,
        "visibility": message.visibility,
        "role": message.role,
        "content": message.content,
        "payload": bounded_json_value(payload, max_bytes=16_000),
        "metadata": bounded_json_value(message.metadata, max_bytes=2_000),
        "parent_message_id": message.parent_message_id,
        "created_at": str(message.created_at),
        "embedding": None,
        "visible_evidence_ids": message.visible_evidence_ids,
    }


def build_roundtrip_context(conversation_id: str, limit: int = 5) -> ConversationContext:
    # Rebuild the Pydantic schema so ConversationContext accepts the current
    # ConversationMessage class rather than a class object from a prior reload.
    ConversationContext.model_rebuild(force=True)
    conversation_repository = get_conversation_repo()
    resolved_conversation_id = UUID(conversation_id)
    conversation = conversation_repository.get_conversation(resolved_conversation_id)
    latest_summary = conversation_repository.get_latest_summary(resolved_conversation_id)
    after_index = latest_summary.message_index_cutoff if latest_summary else None
    conversation_roundtrips = conversation_repository.list_roundtrips(
        resolved_conversation_id,
        limit=limit,
        after_message_index=after_index,
        newest_first=True,
    )
    latest_summary_for_context = (
        latest_summary
        if latest_summary is not None and latest_summary.message_index_cutoff != 0
        else None
    )
    # Keep the ordered message stream for model callers. The
    # visible subset is derived separately for summaries and chat history.
    messages: list[dict] = []
    related_evidence_ids: list[str] = []
    seen_related_evidence_ids: set[str] = set()
    # list_roundtrips returns only completed roundtrips. ConversationRepository
    # returns this result in chronological order even
    # when newest_first=True is used to select the most recent window. Keep
    # the selected window in oldest-to-newest order for the LLM message list.
    for roundtrip in conversation_roundtrips:
        for evidence_id in (roundtrip.metadata or {}).get("related_evidence_ids", []):
            if isinstance(evidence_id, str) and evidence_id.strip() and evidence_id not in seen_related_evidence_ids:
                seen_related_evidence_ids.add(evidence_id)
                related_evidence_ids.append(evidence_id)
        roundtrip_messages = get_message_repo().list_messages(
            roundtrip.id,
            include_internal=True,
            exclude_subagents=True,
        )
        for message in roundtrip_messages:
            if not message.content.strip() and not message.payload:
                continue
            if message.kind in {ConversationMessageKind.ASSISTANT, ConversationMessageKind.SYNTHESIS}:
                for evidence_id in (message.payload or {}).get("used_evidence_ids", []):
                    if isinstance(evidence_id, str) and evidence_id.strip() and evidence_id not in seen_related_evidence_ids:
                        seen_related_evidence_ids.add(evidence_id)
                        related_evidence_ids.append(evidence_id)
            if message.kind in {ConversationMessageKind.TOOL_CALL, ConversationMessageKind.TOOL_RESULT}:
                continue
            projected = _project_context_message(message)
            if projected:
                messages.append(projected)

    messages.sort(key=lambda message: message["message_index"])
    # Remove the oldest exchange as a unit, never just one half of a pair.
    while messages and (
        len(messages) > MAX_CONTEXT_MESSAGES
        or len(json.dumps(messages, default=str).encode(UTF8_ENCODING)) > MAX_CONTEXT_BYTES
    ):
        omitted = messages.pop(0)
        if omitted["kind"] == ConversationMessageKind.TOOL_CALL:
            messages = [message for message in messages if message["parent_message_id"] != omitted["id"]]

    return ConversationContext(
        conversation_summary=conversation.summary if conversation else "",
        latest_conversation_summary=(
            latest_summary_for_context.summary if latest_summary_for_context else ""
        ),
        related_evidence_ids=related_evidence_ids,
        messages=messages,
    )
