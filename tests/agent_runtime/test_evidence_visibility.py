from copy import deepcopy
import json
from uuid import uuid4

import pytest
from langchain_core.messages import ToolMessage

from agent_runtime.compaction import filter_evidence, tool_result_for_prompt
from agent_runtime.execution.message_history import append_execution_messages
from retrieval.evidence import ToolResult


@pytest.mark.parametrize("visible_ids, expected", [
    (None, ["selected", "hidden"]),
    ([], []),
    (["selected"], ["selected"]),
])
def test_visibility_filters_nested_copies_without_changing_audit_results(evidence_factory, visible_ids, expected):
    records = [evidence_factory(id=identifier) for identifier in ("selected", "hidden")]
    result = ToolResult(
        evidence=records, visible_evidence_ids=visible_ids,
        result={"items": [{"evidence": [record.model_dump(mode="json") for record in records]}],
                "detail": "Keep non-evidence output"},
    )
    original = result.model_dump(mode="json")

    projected = tool_result_for_prompt(result)

    assert [record.id for record in projected.evidence] == expected
    assert [record["id"] for record in projected.result["items"][0]["evidence"]] == expected
    assert projected.result["detail"] == "Keep non-evidence output"
    assert projected.visible_evidence_ids == visible_ids
    assert "visible_evidence_ids" not in projected.model_dump()
    assert result.model_dump(mode="json") == original
    assert [record.id for record in result.evidence] == ["selected", "hidden"]
    assert tool_result_for_prompt(projected).model_dump() == projected.model_dump()


def test_filter_preserves_errors_execution_context_and_free_text():
    source = {
        "error": "Provider failed", "tool_call_id": "execution-id",
        "detail": "An evidence ID mentioned in text is not redacted: hidden",
        "evidence": [{"id": "hidden"}],
        "nested": [{"evidence": [{"id": "hidden"}], "status": "error"}],
    }
    original = deepcopy(source)

    projected = filter_evidence(source, set())

    assert projected == {**source, "evidence": [], "nested": [{"evidence": [], "status": "error"}]}
    assert source == original


def test_lookup_resurfaces_a_hidden_record_as_a_new_occurrence(
    agent_state_factory, plan_factory, plan_step_factory, evidence_factory,
):
    evidence = evidence_factory(id=str(uuid4()))
    first_step = plan_step_factory(tool="web_search")
    state = agent_state_factory(plan=plan_factory(steps=[first_step]))
    state.direct_tool_results = [ToolResult(
        tool_name=first_step.tool, plan_step_id=first_step.db_id,
        evidence=[evidence], visible_evidence_ids=[],
    )]
    append_execution_messages(state)
    hidden_message = state.reasoner_message_history[-1]
    assert json.loads(hidden_message.content)["evidence"] == []

    lookup_step = plan_step_factory(tool="memory_lookup_evidence")
    state.begin_plan(plan_factory(steps=[lookup_step]))
    state.direct_tool_results.append(ToolResult(
        tool_name=lookup_step.tool, plan_step_id=lookup_step.db_id, evidence=[evidence],
    ))
    append_execution_messages(state)

    assert len(state.reasoner_message_history) == 4
    assert state.reasoner_message_history[1] is hidden_message
    assert json.loads(hidden_message.content)["evidence"] == []
    new_message = state.reasoner_message_history[-1]
    assert isinstance(new_message, ToolMessage)
    assert new_message.id == str(lookup_step.db_id)
    assert json.loads(new_message.content)["evidence"][0]["id"] == "ev_1"
    assert state.evidence_refs == {"ev_1": evidence.id}
    assert [len(tool_result_for_prompt(result).evidence) for result in state.gather_tool_results()] == [0, 1]
    assert [len(result.evidence) for result in state.gather_tool_results()] == [1, 1]


def test_result_visibility_is_local_to_each_record(evidence_factory):
    evidence = evidence_factory()
    results = [ToolResult(evidence=[evidence], visible_evidence_ids=[]), ToolResult(evidence=[evidence])]

    projected = [tool_result_for_prompt(result) for result in results]

    assert projected[0].evidence == []
    assert projected[1].evidence == [evidence]
