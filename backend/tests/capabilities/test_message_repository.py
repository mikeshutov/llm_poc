from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

from capabilities.registry.repository.message_repository import MessageToolRepository


def test_tool_message_lookup_queries_requested_results_in_input_order(
    database_connection_factory, conversation_message_factory,
):
    first = conversation_message_factory(kind="tool_result", role="tool")
    second = conversation_message_factory(kind="tool_result", role="tool")
    connection, cursor = database_connection_factory(rows=[asdict(second), asdict(first)])
    repository = object.__new__(MessageToolRepository)
    repository._repo = type("Repository", (), {"_conn": connection})()
    ids = [first.id, uuid4(), second.id, first.id]

    messages = repository._tool_messages_for_ids(ids)

    assert [message.id for message in messages] == [first.id, second.id, first.id]
    cursor.execute.assert_called_once()
    sql, params = cursor.execute.call_args.args
    assert "id = ANY(%s)" in sql
    assert "kind = 'tool_result'" in sql
    assert "AND NOT compacted" not in sql  # Audit lookup must include all requested results.
    assert params == (ids,)


def test_empty_tool_message_lookup_does_not_query():
    repository = object.__new__(MessageToolRepository)
    assert repository._tool_messages_for_ids([]) == []


def test_list_tool_messages_uses_one_type_specific_projection(conversation_message_factory):
    message = conversation_message_factory(
        kind="tool_result",
        role="tool",
        payload={
            "tool_name": "web_search",
            "status": "completed",
            "input_payload": {"query": "boots"},
            "output_payload": {"result": {"items": []}},
            "evidence": [],
        },
    )
    repository = object.__new__(MessageToolRepository)
    repository._repo = SimpleNamespace(
        list_messages=Mock(return_value=[message]),
    )
    repository._tool_messages_for_ids = Mock(return_value=[message])

    raw_messages = repository.list_tool_messages(
        type=MessageToolRepository.ListType.RESULT_MESSAGES,
        roundtrip_id=message.roundtrip_id,
    )
    calls = repository.list_tool_messages(
        type=MessageToolRepository.ListType.CALLS,
        message_ids=[message.id],
    )
    results = repository.list_tool_messages(
        type=MessageToolRepository.ListType.RESULTS,
        message_ids=[message.id],
    )

    assert raw_messages == [message]
    assert calls[0].id == message.id
    assert results[0].tool_name == "web_search"
    repository._repo.list_messages.assert_called_once_with(message.roundtrip_id, include_internal=True)
    assert repository._tool_messages_for_ids.call_count == 2


def test_tool_messages_record_the_executing_agent_name(
    recording_conversation_repository_factory, plan_step_factory,
):
    conversation_repository = recording_conversation_repository_factory()
    repository = object.__new__(MessageToolRepository)
    repository._repo = conversation_repository

    repository.append_tool_call(
        uuid4(), None, plan_step_factory(tool="web_search"),
        is_subagent=True, subagent_name="research",
    )

    assert len(conversation_repository.messages) == 2
    assert all(message["is_subagent"] for message in conversation_repository.messages)
    assert all(message["subagent_name"] == "research" for message in conversation_repository.messages)
