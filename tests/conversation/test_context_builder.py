from dataclasses import replace
from uuid import uuid4
from unittest.mock import patch

import pytest

from conversation.context_builder import build_roundtrip_context
from agent_runtime.models.agent_prompt import AgentPrompt, PromptSectionKeys
from tests.fixtures.evidence import selected_evidence


def test_context_uses_ordered_visible_messages(context_repository_factory):
    repository = context_repository_factory()
    with patch("conversation.context_builder.get_conversation_repo", return_value=repository):
        context = build_roundtrip_context(str(repository.roundtrip.conversation_id))

    assert [message.content for message in context.messages] == ["Find boots.", "Here are boots."]
    assert context.conversation_summary == ""
    assert repository.message_queries == [(repository.roundtrip.id, True)]


def test_context_keeps_pairs_and_filters_only_evidence(
    conversation_tool_exchange_factory,
    context_repository_factory,
):
    repository = context_repository_factory()
    call, result = conversation_tool_exchange_factory(
        roundtrip_id=repository.roundtrip.id, sequence=2,
        visible_evidence_ids=[],
        call_overrides={"content": "search"},
        result_overrides={"payload": {"tool_name": "web_search", "evidence": [{"id": "ev-1"}]}},
    )
    repository.messages.extend([call, result])
    with patch("conversation.context_builder.get_conversation_repo", return_value=repository):
        context = build_roundtrip_context(str(repository.roundtrip.conversation_id))

    assert [message.kind for message in context.messages] == ["user", "assistant", "tool_call", "tool_result"]
    assert context.messages[-1].payload["evidence"] == []
    assert repository.list_messages(repository.roundtrip.id)[-2:] == [call, result]
    assert result.payload["evidence"] == [{"id": "ev-1"}]


def test_reloaded_prompt_filters_nested_records_and_keeps_checkpoint_results(
    conversation_tool_exchange_factory, context_repository_factory,
):
    repository = context_repository_factory(messages=[])
    source_pair = conversation_tool_exchange_factory(
        roundtrip_id=repository.roundtrip.id, visible_evidence_ids=["selected"],
        result_overrides={"payload": {
            "tool_name": "web_search",
            "evidence": [{"id": "selected"}, {"id": "hidden"}],
            "output_payload": {"result": {
                "evidence": [{"id": "selected"}, {"id": "hidden"}], "detail": "Keep result details",
            }},
        }},
    )
    checkpoint_pair = conversation_tool_exchange_factory(
        tool="add_checkpoint", roundtrip_id=repository.roundtrip.id, sequence=2,
        result_overrides={"payload": {"tool_name": "add_checkpoint", "output_payload": {
            "result": {"checkpoint": "Reviewed these sources", "relevant_evidence": selected_evidence("selected")},
        }}},
    )
    repository.messages = [*source_pair, *checkpoint_pair]
    with patch("conversation.context_builder.get_conversation_repo", return_value=repository):
        context = build_roundtrip_context(str(repository.roundtrip.conversation_id))
    prompt = AgentPrompt(instruction="Answer", conversation_context=context)
    prompt.include_section(PromptSectionKeys.CONVERSATION_CONTEXT)
    content = "\n".join(str(message.content) for message in prompt.build_messages())
    assert "hidden" not in content
    assert "selected" in content
    assert "Keep result details" in content
    assert "Reviewed these sources" in content
    assert source_pair[1].payload["evidence"] == [{"id": "selected"}, {"id": "hidden"}]


@pytest.mark.parametrize("memory_payload", [
    {"operation": "checkpoint_replaced"},
    {"error": "write failed"},
])
def test_context_does_not_reconstruct_compaction_from_memory_results(
    conversation_message_factory,
    conversation_tool_exchange_factory,
    context_repository_factory,
    memory_payload,
):
    repository = context_repository_factory()
    call, result = conversation_tool_exchange_factory(
        roundtrip_id=repository.roundtrip.id, sequence=2, call_overrides={"content": "search"},
    )
    memory = conversation_message_factory(
        roundtrip_id=repository.roundtrip.id,
        sequence=4,
        kind="tool_result",
        visibility="internal",
        role="tool",
        content="",
        payload={"tool_name": "add_checkpoint", "output_payload": {"result": memory_payload}},
    )
    repository.messages.extend([call, result, memory])
    with patch("conversation.context_builder.get_conversation_repo", return_value=repository):
        context = build_roundtrip_context(str(repository.roundtrip.conversation_id))

    assert [message.id for message in context.messages] == [message.id for message in repository.messages]


def test_context_filters_compaction_independently_across_roundtrips(
    conversation_message_factory,
    context_repository_factory,
):
    repository = context_repository_factory()
    second = replace(repository.roundtrip, id=uuid4(), message_index=2)
    repository = context_repository_factory(
        roundtrips=[repository.roundtrip, second], messages=repository.messages,
    )
    reviewed = conversation_message_factory(
        roundtrip_id=repository.roundtrip.id,
        sequence=2,
        kind="tool_result",
        visibility="internal",
        role="tool",
        content="",
        payload={"tool_name": "web_search", "evidence": [{"id": "source"}]},
        visible_evidence_ids=[],
    )
    later = replace(reviewed, id=uuid4(), roundtrip_id=second.id, visible_evidence_ids=None)
    repository.messages.extend([reviewed, later])
    with patch("conversation.context_builder.get_conversation_repo", return_value=repository):
        context = build_roundtrip_context(str(repository.roundtrip.conversation_id))

    assert reviewed.id in {message.id for message in context.messages}
    assert context.messages[-2].payload["evidence"] == []
    assert context.messages[-1].payload["evidence"] == [{"id": "source"}]
    assert later.id in {message.id for message in context.messages}


def test_context_projects_out_internal_trace_messages(
    conversation_message_factory,
    context_repository_factory,
):
    repository = context_repository_factory()
    repository.messages.insert(1, conversation_message_factory(
        roundtrip_id=repository.roundtrip.id,
        sequence=1,
        kind="assistant",
        visibility="internal",
        role="assistant",
        content="full prompt should not be context",
        payload={"sections_raw": {"large": "x" * 10000}},
    ))
    with patch("conversation.context_builder.get_conversation_repo", return_value=repository):
        context = build_roundtrip_context(str(repository.roundtrip.conversation_id))

    assert all(message.visibility == "visible" for message in context.messages)


def test_context_excludes_subagent_tool_entries(conversation_message_factory, context_repository_factory):
    repository = context_repository_factory()
    repository.messages.append(conversation_message_factory(
        roundtrip_id=repository.roundtrip.id,
        sequence=2,
        kind="tool_result",
        visibility="internal",
        role="tool",
        content="",
        payload={"tool_name": "web_search"},
        is_subagent=True,
        subagent_name="delegate",
    ))
    with patch("conversation.context_builder.get_conversation_repo", return_value=repository):
        context = build_roundtrip_context(str(repository.roundtrip.conversation_id))

    assert [message.kind for message in context.messages] == ["user", "assistant"]


@pytest.mark.parametrize("limit", ["count", "bytes"])
def test_context_trimming_removes_entire_exchange(
    conversation_tool_exchange_factory,
    context_repository_factory,
    monkeypatch,
    limit,
):
    repository = context_repository_factory()
    call, result = conversation_tool_exchange_factory(
        roundtrip_id=repository.roundtrip.id,
        call_overrides={"content": "x" * 2000},
    )
    final = repository.messages[-1]
    repository.messages = [call, result, final]
    if limit == "count":
        monkeypatch.setattr("conversation.context_builder.MAX_CONTEXT_MESSAGES", 2)
    else:
        monkeypatch.setattr("conversation.context_builder.MAX_CONTEXT_BYTES", 1500)
    with patch("conversation.context_builder.get_conversation_repo", return_value=repository):
        context = build_roundtrip_context(str(repository.roundtrip.conversation_id))

    assert [message.id for message in context.messages] == [final.id]


@pytest.mark.parametrize("limit_name, limit", [("MAX_CONTEXT_MESSAGES", 3), ("MAX_CONTEXT_BYTES", 2000)])
def test_context_limits_trim_complete_exchanges(
    limit_name, limit, monkeypatch, context_repository_factory, conversation_tool_exchange_factory,
):
    repository = context_repository_factory()
    old_pair = conversation_tool_exchange_factory(
        roundtrip_id=repository.roundtrip.id, sequence=2,
        result_overrides={"payload": {"tool_name": "web_search", "output_payload": {"result": {"text": "x" * 5000}}}},
    )
    new_pair = conversation_tool_exchange_factory(roundtrip_id=repository.roundtrip.id, sequence=4)
    repository.messages.extend([*old_pair, *new_pair])
    monkeypatch.setattr("conversation.context_builder.get_conversation_repo", lambda: repository)
    monkeypatch.setattr(f"conversation.context_builder.{limit_name}", limit)
    context = build_roundtrip_context(str(repository.roundtrip.conversation_id))
    ids = {message.id for message in context.messages}
    assert all(message.id not in ids for message in old_pair)
    assert all(message.id in ids for message in new_pair)


def test_context_replays_bounded_results_without_raw_provider_output(
    monkeypatch, context_repository_factory, conversation_tool_exchange_factory,
):
    repository = context_repository_factory()
    pair = conversation_tool_exchange_factory(
        roundtrip_id=repository.roundtrip.id, sequence=2,
        result_overrides={"payload": {
            "tool_name": "web_search", "status": "error", "error_message": "Provider unavailable",
            "output_payload": {"result": {"text": "x" * 10000}, "raw_payload": "private provider response"},
        }},
    )
    repository.messages.extend(pair)
    monkeypatch.setattr("conversation.context_builder.get_conversation_repo", lambda: repository)
    context = build_roundtrip_context(str(repository.roundtrip.conversation_id))
    assert len(context.messages[-1].payload["result"]["text"]) < 10000
    prompt = AgentPrompt(instruction="", conversation_context=context)
    prompt.include_section(PromptSectionKeys.CONVERSATION_CONTEXT)
    messages = prompt.build_messages()
    assert "Provider unavailable" in messages[-1].content
    assert "private provider response" not in messages[-1].content
    assert pair[1].payload["output_payload"]["raw_payload"] == "private provider response"
