import json
from importlib import import_module
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from agent_runtime.evidence_refs import project_evidence_refs, resolve_evidence_refs
from agent_runtime.evaluation.evaluator import _apply_evaluation
from agent_runtime.evaluation.prompts.evaluator_prompt import build_evaluator_prompt
from agent_runtime.execution.message_history import append_execution_messages
from agent_runtime.execution.tool_executor import run_executor
from agent_runtime.models.agent_prompt import EvidenceStep
from agent_runtime.models.agent_checkpoint import Checkpoint
from agent_runtime.models.evaluation_result import EvaluationResult
from agents.coding.profile import CODING_PROFILE
from agents.delegate.profile import DELEGATE_PROFILE
from agents.main.agent import run_reasoner
from agents.main.prompts import build_reasoner_prompt
from agents.main.request import TOP_LEVEL_PROFILE
from agent_runtime.models.decision import DecisionStatus
from agent_runtime.strategies.react.decision import DecisionResult
from agent_runtime.strategies.react.subagent_prompt import build_subagent_decision_prompt
from capabilities.discovery.models import CapabilityDiscoveryResult
from conversation.models.context import ConversationContext
from retrieval.evidence import ToolResult
from tests.fixtures.evidence import selected_evidence


def test_projection_reuses_refs_without_mutating_sources(evidence_factory):
    canonical_id = str(uuid4())
    source = evidence_factory(id=canonical_id).model_dump(mode="json")
    payload = {"evidence": [source], "result": {"evidence": [source], "relevant_evidence": selected_evidence(canonical_id)}}
    references = {}
    projected = project_evidence_refs(payload, references)
    assert references == {"ev_1": canonical_id}
    assert projected["evidence"][0]["id"] == "ev_1"
    assert projected["result"]["evidence"][0]["id"] == "ev_1"
    assert projected["result"]["relevant_evidence"] == selected_evidence("ev_1")
    assert payload["evidence"][0]["id"] == canonical_id
    assert project_evidence_refs(projected, references) == projected


def test_resolution_only_changes_evidence_fields_and_handoff_notes():
    canonical_id = str(uuid4())
    args = {"evidence_ids": ["ev_1"], "file_name": "ev_1.py", "content": "ev_1 = 123", "task": "Read ev_1"}
    resolved = resolve_evidence_refs(args, {"ev_1": canonical_id})
    assert resolved == {"evidence_ids": [canonical_id], "file_name": "ev_1.py", "content": "ev_1 = 123", "task": f"Read {canonical_id}"}
    assert args["evidence_ids"] == ["ev_1"]
    with pytest.raises(ValueError, match="Unknown evidence reference"):
        resolve_evidence_refs({"evidence_ids": ["ev_999"]}, {"ev_1": canonical_id})


def test_resolution_converts_state_update_retained_evidence_ids():
    canonical_id = str(uuid4())

    resolved = resolve_evidence_refs(
        {"retain_evidence_ids": ["ev_1"]},
        {"ev_1": canonical_id},
    )

    assert resolved == {"retain_evidence_ids": [canonical_id]}


def test_persisted_tool_inputs_and_checkpoint_outputs_use_canonical_ids(
    checkpoint_state_factory, recording_tool_repository, plan_factory, plan_step_factory, evidence_factory,
):
    state = checkpoint_state_factory()
    state.execution_context.roundtrip_id = uuid4()
    canonical_id = str(uuid4())
    state.direct_tool_results = [ToolResult(tool_name="web_search", evidence=[evidence_factory(id=canonical_id)])]
    project_evidence_refs({"evidence_ids": [canonical_id]}, state.evidence_refs)
    state.begin_plan(plan_factory(steps=[plan_step_factory(tool="add_checkpoint", args={
        "relevant_evidence": selected_evidence("ev_1"), "note": "Verified ev_1",
    })]))
    run_executor(state)
    record = next(iter(recording_tool_repository.records.values()))
    assert record["input_payload"]["relevant_evidence"] == selected_evidence(canonical_id)
    assert record["input_payload"]["note"] == f"Verified {canonical_id}"
    assert record["output_payload"].result["relevant_evidence"] == selected_evidence(canonical_id)
    assert state.checkpoints.entries[-1].model_dump()["relevant_evidence"] == selected_evidence(canonical_id)
    assert len(state.reasoner_message_history) == 2
    prompt, _ = build_reasoner_prompt(state)
    assert "checkpoint" not in prompt.sections_raw
    assert json.loads(state.reasoner_message_history[-1].content)["result"]["relevant_evidence"] == selected_evidence("ev_1")
    assert recording_tool_repository.visible_evidence == {}


def test_prior_conversation_evidence_gets_local_refs_without_mutating_history(
    checkpoint_state_factory, conversation_tool_exchange_factory, evidence_factory, plan_factory, plan_step_factory,
):
    canonical_id = str(uuid4())
    source = evidence_factory(id=canonical_id).model_dump(mode="json")
    call, result = conversation_tool_exchange_factory(tool="web_search", result_overrides={
        "payload": {"tool_name": "web_search", "evidence": [source]},
    })
    state = checkpoint_state_factory()
    state.execution_context.conversation_context = ConversationContext(messages=[call, result])
    prompt, _ = build_reasoner_prompt(state)
    messages = prompt.build_messages()
    assert json.loads(messages[-1].content)["evidence"][0]["id"] == "ev_1"
    assert prompt.evidence_refs == {"ev_1": canonical_id}
    assert result.payload["evidence"][0]["id"] == canonical_id
    state.begin_plan(plan_factory(steps=[plan_step_factory(tool="add_checkpoint", args={
        "relevant_evidence": selected_evidence("ev_1"),
    })]))
    run_executor(state)
    assert state.checkpoints.entries[-1].model_dump()["relevant_evidence"] == selected_evidence(canonical_id)


def test_refs_survive_compaction_and_resolve_for_checkpoint_and_lookup(
    checkpoint_state_factory, evidence_factory, plan_factory, plan_step_factory, monkeypatch,
):
    state = checkpoint_state_factory(profile=CODING_PROFILE)
    canonical_id = str(uuid4())
    source = evidence_factory(id=canonical_id)
    source_step = plan_step_factory(tool="web_search")
    state.begin_plan(plan_factory(steps=[source_step]))
    state.direct_tool_results = [ToolResult(tool_name="web_search", plan_step_id=source_step.db_id, evidence=[source])]
    append_execution_messages(state)
    assert json.loads(state.reasoner_message_history[1].content)["evidence"][0]["id"] == "ev_1"

    state.begin_plan(plan_factory(steps=[plan_step_factory(tool="add_checkpoint", args={
        "relevant_evidence": selected_evidence("ev_1"), "note": "Checked ev_1",
    })]))
    run_executor(state)
    record = state.checkpoints.entries[-1].model_dump()
    assert record["relevant_evidence"] == selected_evidence(canonical_id)
    assert record["note"] == f"Checked {canonical_id}"
    assert len(state.reasoner_message_history) == 4
    assert state.evidence_refs == {"ev_1": canonical_id}
    prompt, _ = build_reasoner_prompt(state)
    assert canonical_id not in prompt.build_messages()[0].content
    assert "ev_1" in state.reasoner_message_history[-1].content

    looked_up = []

    def lookup(ids, **kwargs):
        looked_up.append(ids)
        return {canonical_id: source}

    module = import_module("capabilities.tools.memories.lookup_evidence")
    monkeypatch.setattr(module, "EvidenceRepository", lambda: SimpleNamespace(get_by_ids=lookup))
    state.begin_plan(plan_factory(steps=[plan_step_factory(tool="memory_lookup_evidence", args={"evidence_ids": ["ev_1"]})]))
    run_executor(state)
    assert looked_up == [[canonical_id]]
    assert state.direct_tool_results[-1].evidence[0].id == canonical_id
    assert json.loads(state.reasoner_message_history[-1].content)["evidence"][0]["id"] == "ev_1"
    assert state.evidence_refs == {"ev_1": canonical_id}

    saved = state.checkpoints.render()
    state.begin_plan(plan_factory(steps=[plan_step_factory(tool="add_checkpoint", args={
        "relevant_evidence": selected_evidence("ev_999"),
    })]))
    run_executor(state)
    assert state.direct_tool_results[-1].status == "rejected"
    assert "Unknown evidence reference" in state.direct_tool_results[-1].result["error"]
    assert state.checkpoints.render() == saved
    assert state.evidence_refs == {"ev_1": canonical_id}


def test_delegation_resolves_parent_refs_and_projects_child_refs_independently(
    checkpoint_state_factory, agent_state_factory, evidence_factory, plan_factory, plan_step_factory, monkeypatch,
):
    parent = checkpoint_state_factory(profile=TOP_LEVEL_PROFILE)
    first_id, selected_id = str(uuid4()), str(uuid4())
    project_evidence_refs({"evidence_ids": [first_id, selected_id]}, parent.evidence_refs)
    children = []

    def child_runner(child):
        children.append(child)
        assert child.evidence_refs == {}
        assert child.inputs.evidence_ids == [selected_id]
        assert child.inputs.task == f"Review {selected_id}"
        prompt, _ = build_subagent_decision_prompt(child)
        prompt.build_messages()
        assert child.evidence_refs == {"ev_1": selected_id}
        child.begin_plan(plan_factory(steps=[plan_step_factory(tool="add_checkpoint", args={
            "relevant_evidence": selected_evidence("ev_1"), "task_completed": True,
        })]))
        child.direct_tool_results = [ToolResult(tool_name="web_search", evidence=[evidence_factory(id=selected_id)])]
        return run_executor(child)

    monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery", lambda *args, **kwargs: CapabilityDiscoveryResult())
    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: child_runner)
    parent.begin_plan(plan_factory(steps=[plan_step_factory(tool="delegate", args={
        "task": "Review ev_2", "evidence_ids": ["ev_2"],
    })]))
    run_executor(parent)
    assert parent.direct_tool_results[-1].result["relevant_evidence"] == selected_evidence(selected_id)
    assert parent.direct_tool_results[-1].evidence == []
    projected = json.loads(parent.reasoner_message_history[-1].content)["result"]
    assert projected["relevant_evidence"] == selected_evidence("ev_2")
    assert "Supporting finding [ev_2]" in projected["checkpoints"]
    assert parent.evidence_refs == {"ev_1": first_id, "ev_2": selected_id}
    assert children[0].evidence_refs is not parent.evidence_refs
    assert parent.substates == {children[0].execution.id: children[0]}


def test_evaluator_resolves_local_selections_to_uuid_results(agent_state_factory, evidence_factory):
    state = agent_state_factory()
    canonical_id = str(uuid4())
    steps = [EvidenceStep(type="test", evidence=[evidence_factory(id=canonical_id)])]
    prompt = build_evaluator_prompt(state, steps)
    prompt.sections_raw
    assert state.evidence_refs == {"ev_1": canonical_id}
    _apply_evaluation(state, EvaluationResult(status="SATISFIED", relevant_evidence=["ev_1"]), steps)
    assert state.result.relevant_evidence_ids == [UUID(canonical_id)]


def test_main_response_resolves_citation_references(agent_state_factory, plan_factory, monkeypatch):
    state = agent_state_factory(profile=TOP_LEVEL_PROFILE)
    canonical_id = str(uuid4())
    state.evidence_refs = {"ev_1": canonical_id}
    state.checkpoints.entries.append(Checkpoint(task_completed=True))
    monkeypatch.setattr("agents.main.agent.run_decision", lambda *args, **kwargs: DecisionResult(
        plan=plan_factory(steps=[]), status=DecisionStatus.SATISFIED,
        raw_content=json.dumps({"result": [{"content": "A supported answer.", "evidence_ids": ["ev_1"]}]}),
    ))
    run_reasoner(state)
    assert state.reasoner_result.result[0].evidence_ids == [canonical_id]
