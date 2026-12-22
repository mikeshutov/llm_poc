from dataclasses import asdict
from pathlib import Path
from uuid import uuid4
from common.config import ROLE_USER, ROLE_TOOL
from conversation.models.messages import ConversationMessageKind
from conversation.models.roundtrips import ConversationRoundtripStatus

import pytest


def test_query_newer_user_messages_is_read_only(message_repository_factory, conversation_message_factory):
    conversation_ids = [uuid4(), uuid4()]
    messages = [conversation_message_factory(conversation_id=conversation_ids[0], message_index=index)
                for index in [8, 12]]
    repository, cursor = message_repository_factory(rows=[asdict(message) for message in messages])
    assert repository.list_messages(
        conversation_ids=conversation_ids,
        after_message_index=7,
        role=ROLE_USER,
    ) == messages
    sql, parameters = cursor.execute.call_args.args
    assert parameters == (conversation_ids, 7, ROLE_USER)
    assert "message_index > %s" in sql and "role = %s" in sql
    assert "ORDER BY message_index ASC" in sql and "UPDATE" not in sql
    assert messages[0].roundtrip_id != messages[1].roundtrip_id


def test_list_messages_after_index_queries_the_whole_conversation(
    message_repository_factory,
    conversation_message_factory,
):
    conversation_id = uuid4()
    messages = [conversation_message_factory(conversation_id=conversation_id, message_index=index)
                for index in [8, 12]]
    repository, cursor = message_repository_factory(rows=[asdict(message) for message in messages])

    assert repository.list_messages_after_index(conversation_id, 7) == messages

    sql, parameters = cursor.execute.call_args.args
    assert parameters == ([conversation_id], 7, "visible")
    assert "message_index > %s" in sql
    assert "visibility = %s" in sql
    assert "is_subagent" in sql
    assert "role = %s" not in sql


def test_triggering_cursor_uses_first_user_message(message_repository_factory):
    repository, cursor = message_repository_factory(row={"message_index": 7})
    assert repository.get_triggering_message_index(uuid4()) == 7
    assert "ORDER BY message_index ASC LIMIT 1" in cursor.execute.call_args.args[0]
    cursor.fetchone.return_value = None
    with pytest.raises(ValueError, match="triggering"):
        repository.get_triggering_message_index(uuid4())


def test_append_allocates_both_indexes_in_one_statement(message_repository_factory, conversation_message_factory):
    message = conversation_message_factory(message_index=23, sequence=4)
    repository, cursor = message_repository_factory(row=asdict(message))
    saved = repository.create_message(message.roundtrip_id, kind=ConversationMessageKind.TOOL_RESULT, role=ROLE_TOOL)
    assert saved.message_index == 23 and saved.sequence == 4
    cursor.execute.assert_called_once()
    sql = cursor.execute.call_args.args[0]
    assert "next_message_index = next_message_index + 1" in sql
    assert "next_message_sequence = next_message_sequence + 1" in sql
    assert "MAX(" not in sql
    assert "FROM conversation_index" in sql


def test_migration_backfill_ownership_and_cascades():
    migration = (Path(__file__).parents[2] / "db/migrations/035_agent_execution_state.sql").read_text()
    assert "PARTITION BY rt.conversation_id" in migration
    assert "ORDER BY rt.message_index, cm.sequence, cm.id" in migration
    assert "FOREIGN KEY (roundtrip_id, conversation_id)" in migration
    assert "UNIQUE INDEX conversation_message_global_index" in migration
    assert "roundtrip_id UUID UNIQUE REFERENCES conversation_roundtrip(id) ON DELETE CASCADE" in migration
    assert "parent_state_id UUID REFERENCES agent_state(id) ON DELETE CASCADE" in migration
    assert "CHECK ((roundtrip_id IS NOT NULL) <> (parent_state_id IS NOT NULL))" in migration
    assert "INSERT INTO agent_state" not in migration
    assert "progress_node TEXT," in migration
    assert "progress_phase" not in migration


@pytest.mark.parametrize("after_index", [None, 7])
def test_completed_roundtrip_queries_use_status_enum(conversation_repository_factory, after_index):
    repository, cursor = conversation_repository_factory()
    repository.list_roundtrips([uuid4()], after_message_index=after_index)
    query, parameters = cursor.execute.call_args.args
    assert "rt.status = %s" in query
    assert parameters[-2] == ConversationRoundtripStatus.COMPLETED.value


def test_roundtrip_status_is_typed(conversation_roundtrip_factory):
    roundtrip = conversation_roundtrip_factory(status=ConversationRoundtripStatus.PENDING.value)
    assert roundtrip.status is ConversationRoundtripStatus.PENDING
