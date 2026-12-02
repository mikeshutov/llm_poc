from dataclasses import asdict
from uuid import uuid4


def test_context_query_filters_dedicated_column_but_audit_query_does_not(
    conversation_message_factory,
    conversation_repository_factory,
):
    repository, cursor = conversation_repository_factory()
    message = conversation_message_factory(
        kind="tool_result",
        visibility="internal",
        role="tool",
        compacted=True,
    )
    cursor.fetchall.return_value = [asdict(message)]

    assert repository.list_messages(message.roundtrip_id) == [message]
    audit_query = cursor.execute.call_args.args[0]
    assert "AND NOT compacted" not in audit_query
    assert "compacted" in audit_query.split("FROM")[0]

    repository.list_messages(message.roundtrip_id, exclude_compacted=True)
    query, parameters = cursor.execute.call_args.args
    assert "AND NOT compacted" in query
    assert "metadata->>" not in query
    assert parameters == [message.roundtrip_id]


def test_marks_exact_result_ids_and_their_parent_calls_without_deleting(conversation_repository_factory, message_tool_repository_factory):
    repository, cursor = conversation_repository_factory()
    tools = message_tool_repository_factory(repository=repository)
    result_ids = [uuid4(), uuid4()]

    tools.mark_compacted(result_ids)

    query, parameters = cursor.execute.call_args.args
    assert parameters == (result_ids,)
    assert "WHERE id = ANY(%s) AND kind = 'tool_result'" in query
    assert "SET compacted = TRUE" in query
    assert "message.id = results.id OR message.id = results.parent_message_id" in query
    assert "message.roundtrip_id = results.roundtrip_id" in query
    assert "AND NOT message.compacted" in query
    assert "payload->>'compactable' IS DISTINCT FROM 'false'" in query
    assert "DELETE" not in query
    assert "metadata" not in query


def test_empty_compaction_does_not_query(conversation_repository_factory, message_tool_repository_factory):
    repository, cursor = conversation_repository_factory()
    tools = message_tool_repository_factory(repository=repository)

    tools.mark_compacted([])

    repository._conn.cursor.assert_not_called()


def test_append_persists_explicit_compacted_flag(
    conversation_message_factory,
    conversation_repository_factory,
):
    repository, cursor = conversation_repository_factory()
    message = conversation_message_factory(
        kind="tool_result",
        visibility="internal",
        role="tool",
        compacted=True,
    )
    cursor.fetchone.return_value = asdict(message)

    saved = repository.append_message(
        message.roundtrip_id, kind=message.kind, role=message.role, visibility="internal", compacted=True,
    )

    query, parameters = cursor.execute.call_args.args
    assert "subagent_name, compacted, embedding" in query
    assert parameters[10] is True
    assert query.count("%s") == len(parameters)
    assert saved.compacted is True
    assert saved.metadata == {}
