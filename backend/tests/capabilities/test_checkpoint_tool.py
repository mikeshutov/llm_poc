import json
from uuid import uuid4

import pytest
from pydantic import ValidationError

from agent_runtime.context import bind_agent_context
from agent_runtime.execution.tool_executor import run_executor
from agent_runtime.models.agent_checkpoint import AgentToolResult, Checkpoint, CheckpointState
from agent_runtime.models.agent_result import AnswerStatus, ExecutionStatus
from agent_runtime.planning.prompts.planner_prompt import build_planner_prompt
from capabilities.adapters.workspace.checkpoint import add_checkpoint
from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY
from retrieval.evidence import ToolResult
from tests.fixtures.evidence import selected_evidence


def test_checkpoint_registration_is_serial_and_has_no_legacy_edit_modes():
    registered = GLOBAL_TOOL_REGISTRY.get("add_checkpoint")
    assert not registered.can_run_concurrently
    assert set(Checkpoint.model_fields) == {"relevant_evidence", "note", "task_completed"}


def test_checkpoints_append_with_deterministic_evidence_metadata(checkpoint_state_factory, evidence_factory):
    state = checkpoint_state_factory()
    sources = [evidence_factory(id=f"ev-{index}") for index in range(9)]
    state.direct_tool_results = [ToolResult(tool_name="web_search", evidence=sources)]
    with bind_agent_context(state):
        first = add_checkpoint.invoke({
            "relevant_evidence": selected_evidence(*(item.id for item in sources[:7]), sources[0].id),
            "note": "Reviewed the report.",
        })
        original = list(state.checkpoints.entries)
        add_checkpoint.invoke({"note": "Identified a gap."})
    records = [entry.model_dump() for entry in state.checkpoints.entries]
    assert state.checkpoints.entries[:1] == original
    assert len(records) == 2
    assert records[0]["relevant_evidence"] == selected_evidence(*(item.id for item in sources[:7]))
    assert state.checkpoints.entries[0].relevant_evidence_count == 7
    assert "evidence_ids" not in records[0]
    assert "evaluated_evidence_count" not in records[0]
    assert "evidence_ids" not in first.result
    assert state.checkpoints.entries[0].checkpoint == "Reviewed the report.\n" + "\n".join(
        f"Supporting finding [ev-{index}]" for index in range(7)
    )
    assert state.checkpoints.entries[1].relevant_evidence_count == 0
    assert first.evidence == []
    prompt, _ = build_planner_prompt(state)
    assert "Reviewed the report." not in prompt.build_messages()[0].content
    assert "checkpoint" not in prompt.sections_raw


@pytest.mark.parametrize("args", [
    {}, {"note": ""}, {"note": "line one\nline two"},
    {"note": "Saved", "content": "Replacement"},
    {"tool_name": "web_search", "evidence_ids": ["ev-1"], "relevant_evidence": selected_evidence("ev-2")},
    {"note": "Saved", "relevant_evidence_count": 100},
    {"note": "Saved", "evidence_assessments": []},
    {"tool_name": "web_search"},
    {"note": "Saved", "checkpoint": "Invented summary"},
    {"relevant_evidence_ids": ["ev-1"]},
    {"relevant_evidence": ["ev-1"]},
    {"relevant_evidence": [{"id": "ev-1"}]},
    {"relevant_evidence": [{"relevance": "Useful figure"}]},
    {"relevant_evidence": [{"id": "ev-1", "relevance": "   "}]},
    {"relevant_evidence": [{"id": "", "relevance": "Useful figure"}]},
])
def test_invalid_checkpoints_do_not_write_or_compact(checkpoint_state_factory, monkeypatch, args):
    state = checkpoint_state_factory()
    filtered = []
    monkeypatch.setattr(state, "filter_checkpoint_evidence", lambda ids: filtered.append(ids))
    with bind_agent_context(state), pytest.raises(ValidationError):
        add_checkpoint.invoke(args)
    assert state.checkpoints.render() == ""
    assert filtered == []


def test_checkpoint_cannot_claim_unobserved_evidence(checkpoint_state_factory, evidence_factory):
    state = checkpoint_state_factory()
    state.direct_tool_results = [ToolResult(tool_name="web_search", evidence=[evidence_factory(id="observed")])]
    with bind_agent_context(state), pytest.raises(ValueError):
        add_checkpoint.invoke({"relevant_evidence": selected_evidence("foreign-source")})
    assert state.checkpoints.render() == ""


def test_checkpoint_normalizes_and_deduplicates_relevant_ids(checkpoint_state_factory, evidence_factory):
    state = checkpoint_state_factory()
    state.direct_tool_results = [ToolResult(tool_name="web_search", evidence=[evidence_factory(id="source-1")])]
    with bind_agent_context(state):
        result = add_checkpoint.invoke({"relevant_evidence": selected_evidence(" source-1 ", "source-1")})
    entry = state.checkpoints.entries[-1].model_dump()
    assert entry["relevant_evidence"] == selected_evidence("source-1")
    assert result.result["relevant_evidence_count"] == 1


def test_checkpoint_records_zero_relevant_evidence(checkpoint_state_factory):
    state = checkpoint_state_factory()
    state.direct_tool_results = [ToolResult(tool_name="web_search")]
    with bind_agent_context(state):
        result = add_checkpoint.invoke({"note": "Nothing relevant."})
    assert result.result["relevant_evidence"] == selected_evidence()
    assert result.result["relevant_evidence_count"] == 0
    assert result.result["checkpoint"] == "Nothing relevant."


def test_checkpoint_can_review_child_handoff_ids_without_loading_sources(checkpoint_state_factory):
    state = checkpoint_state_factory()
    state.direct_tool_results = [ToolResult(tool_name="research", result=AgentToolResult(
        checkpoints="", relevant_evidence=selected_evidence("child-source"),
    ).model_dump())]
    with bind_agent_context(state):
        result = add_checkpoint.invoke({
            "relevant_evidence": selected_evidence("child-source"),
        })
    assert result.result["relevant_evidence_count"] == 1
    assert result.evidence == []
    assert all(not item.evidence for item in state.direct_tool_results)


def test_checkpoint_accepts_known_ids_across_tools_and_delegation(checkpoint_state_factory, evidence_factory):
    state = checkpoint_state_factory()
    state.inputs.evidence_ids = ["inherited-source"]
    state.direct_tool_results = [
        ToolResult(tool_name="web_search", evidence=[evidence_factory(id="discarded-source")]),
        ToolResult(tool_name="web_fetch", evidence=[evidence_factory(id="selected-source")]),
        ToolResult(tool_name="research", result=AgentToolResult(
            checkpoints="", relevant_evidence=selected_evidence("child-source"),
        ).model_dump()),
    ]
    with bind_agent_context(state):
        result = add_checkpoint.invoke({
            "relevant_evidence": selected_evidence("selected-source", "child-source", "inherited-source"),
            "note": "Consolidated the useful findings.",
        })
    assert result.result["relevant_evidence_count"] == 3
    assert result.evidence == []
    assert "discarded-source" not in state.checkpoints.render()


def test_completion_checkpoint_saves_then_finishes(checkpoint_state_factory, plan_factory, plan_step_factory):
    state = checkpoint_state_factory()
    state.begin_plan(plan_factory(steps=[plan_step_factory(
        tool="add_checkpoint", args={"note": "Task completed and verified.", "task_completed": True},
    )]))
    run_executor(state)
    assert state.checkpoints.task_completed
    assert state.result.answer_status == AnswerStatus.SUCCESS
    assert state.result.execution_status == ExecutionStatus.SUCCESS
    assert state.checkpoints.entries[-1].model_dump()["task_completed"] is True
    assert len(state.reasoner_message_history) == 2
    contents = state.checkpoints.render()
    result_count = len(state.direct_tool_results)
    run_executor(state)
    assert state.checkpoints.task_completed
    assert state.result.execution_status == ExecutionStatus.SUCCESS
    assert state.checkpoints.render() == contents
    assert len(state.direct_tool_results) == result_count


def test_agents_own_distinct_checkpoint_objects(checkpoint_state_factory):
    first, second = checkpoint_state_factory(), checkpoint_state_factory()
    with bind_agent_context(first):
        add_checkpoint.invoke({"note": "Only the first agent."})
    assert first.checkpoints is not second.checkpoints
    assert second.checkpoints.render() == ""
    assert "Only the first agent." in first.checkpoints.render()


def test_completion_checkpoint_cannot_run_with_other_tools(checkpoint_state_factory, plan_factory, plan_step_factory):
    state = checkpoint_state_factory()
    state.begin_plan(plan_factory(steps=[plan_step_factory(tool="add_checkpoint"), plan_step_factory(tool="web_search")]))
    with bind_agent_context(state), pytest.raises(ValueError, match="must run alone"):
        add_checkpoint.invoke({"note": "Done.", "task_completed": True})
    assert state.checkpoints.render() == ""


def test_failed_visibility_write_does_not_save_a_checkpoint(checkpoint_state_factory, monkeypatch):
    state = checkpoint_state_factory()

    def fail(ids):
        raise RuntimeError("Database unavailable")

    monkeypatch.setattr(state, "filter_checkpoint_evidence", fail)
    with bind_agent_context(state), pytest.raises(RuntimeError, match="Database unavailable"):
        add_checkpoint.invoke({"note": "Do not persist a failed checkpoint"})
    assert state.checkpoints.render() == ""
    assert state.checkpoint_history_index == 0


def test_checkpoint_retains_factual_findings_and_renders_short_references(
    checkpoint_state_factory, evidence_factory, plan_factory, plan_step_factory,
):
    state = checkpoint_state_factory()
    canonical_id = str(uuid4())
    state.evidence_refs = {"ev_16": canonical_id}
    state.direct_tool_results = [ToolResult(evidence=[evidence_factory(id=canonical_id)])]
    finding = "Panuco: 17.4 Moz AgEq/year, 9.4-year mine life, $1.8B NPV, 111% IRR, 7-month payback"
    state.begin_plan(plan_factory(steps=[plan_step_factory(tool="add_checkpoint", args={
        "relevant_evidence": selected_evidence("ev_16", relevance=finding),
    })]))
    run_executor(state)
    record = state.checkpoints.entries[-1].model_dump()
    assert record["relevant_evidence"] == selected_evidence(canonical_id, relevance=finding)
    assert state.checkpoints.entries[-1].checkpoint == f"{finding} [{canonical_id}]"
    assert "relevant_evidence_ids" not in record
    message = json.loads(state.reasoner_message_history[-1].content)
    assert message["result"]["checkpoint"] == f"{finding} [ev_16]"
    assert message["result"]["relevant_evidence"] == selected_evidence("ev_16", relevance=finding)
    assert message["evidence"] == []


def test_duplicate_selection_uses_latest_relevance():
    entry = Checkpoint(relevant_evidence=[
        *selected_evidence(" source ", relevance="Initial finding"),
        *selected_evidence("source", relevance="Revised finding"),
    ])
    assert entry.relevant_evidence_count == 1
    assert entry.model_dump()["relevant_evidence"] == selected_evidence("source", relevance="Revised finding")


def test_checkpoint_state_is_stable_serializable_and_renders_from_data(checkpoint_state_factory):
    state = checkpoint_state_factory()
    stable = state.checkpoints
    with bind_agent_context(state):
        add_checkpoint.invoke({"note": "Research scope established"})
        add_checkpoint.invoke({"task_completed": True})
    assert state.checkpoints is stable
    restored = CheckpointState.model_validate_json(stable.model_dump_json())
    assert restored == stable
    assert restored.task_completed
    assert restored.render() == stable.render() == "Research scope established"
    assert set(stable.model_dump()) == {"entries"}
