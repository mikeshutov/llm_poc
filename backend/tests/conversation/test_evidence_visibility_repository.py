from dataclasses import asdict
from uuid import uuid4

import pytest

from agent_runtime.compaction import tool_result_for_prompt


@pytest.mark.parametrize("visible_ids", [None, [], ["selected"]])
def test_message_visibility_roundtrip(conversation_message_factory, message_repository_factory, visible_ids):
    repository, cursor = message_repository_factory()
    message = conversation_message_factory(kind="tool_result", role="tool", visibility="internal",
                                           visible_evidence_ids=visible_ids)
    cursor.fetchone.return_value = asdict(message)
    saved = repository.create_message(message.roundtrip_id, kind="tool_result", role="tool",
                                      visible_evidence_ids=visible_ids)
    assert saved.visible_evidence_ids == visible_ids
    query, parameters = cursor.execute.call_args.args
    assert "visible_evidence_ids" in query
    assert parameters[-2] == visible_ids
    cursor.fetchall.return_value = [asdict(message)]
    assert repository.list_messages(message.roundtrip_id) == [message]
    assert "AND NOT compacted" not in cursor.execute.call_args.args[0]


def test_visibility_updates_exact_results_without_changing_sources(conversation_repository_factory,
                                                                  message_tool_repository_factory):
    repository, cursor = conversation_repository_factory()
    tools = message_tool_repository_factory(repository=repository)
    identifiers = [uuid4(), uuid4()]
    tools.set_visible_evidence(identifiers, ["selected"])
    query, parameters = cursor.execute.call_args.args
    assert parameters == (["selected"], identifiers)
    assert "WHERE id = ANY(%s) AND kind = 'tool_result'" in query
    assert "visible_evidence_ids IS NULL" in query
    assert "parent_message_id" not in query
    assert "payload" not in query
    assert "DELETE" not in query


def test_empty_interval_does_not_query(conversation_repository_factory, message_tool_repository_factory):
    repository, _ = conversation_repository_factory()
    message_tool_repository_factory(repository=repository).set_visible_evidence([], [])
    repository._conn.cursor.assert_not_called()


def test_restored_results_keep_source_records_but_prompt_reads_filter_them(
    conversation_message_factory, conversation_repository_factory, message_tool_repository_factory, evidence_factory,
):
    evidence = [evidence_factory(id=identifier).model_dump(mode="json") for identifier in ("selected", "hidden")]
    message = conversation_message_factory(kind="tool_result", role="tool", created_at="2026-11-29T12:00:00Z",
                                           visible_evidence_ids=["selected"], payload={
        "tool_name": "web_search", "evidence": evidence,
        "output_payload": {"result": {"evidence": evidence}},
    })
    repository, _ = conversation_repository_factory(rows=[asdict(message)])
    tools = message_tool_repository_factory(repository=repository)
    restored = tools.list_tool_messages(
        type=tools.ListType.RESULTS,
        message_ids=[message.id],
    )
    assert [item.id for item in restored[0].evidence] == ["selected", "hidden"]
    projected = tool_result_for_prompt(restored[0])
    assert [item.id for item in projected.evidence] == ["selected"]
    assert [item["id"] for item in projected.result["evidence"]] == ["selected"]
    assert len(restored[0].result["evidence"]) == 2
