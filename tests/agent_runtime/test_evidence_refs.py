import json
from uuid import UUID, uuid4

import pytest

from agent_runtime.evidence_refs import project_evidence_refs, resolve_evidence_refs
from agent_runtime.evaluation.evaluator import _apply_evaluation
from agent_runtime.evaluation.prompts.evaluator_prompt import build_evaluator_prompt
from agent_runtime.execution.message_history import append_execution_messages
from agent_runtime.execution.tool_executor import run_executor
from agent_runtime.models.agent_prompt import EvidenceStep
from agent_runtime.models.decision import DecisionStatus
from agent_runtime.models.evaluation_result import EvaluationResult
from agent_runtime.planning.prompts.planner_prompt import build_planner_prompt
from agent_runtime.strategies.react.decision import DecisionResult
from agent_runtime.strategies.react.subagent_prompt import build_subagent_decision_prompt
from agents.delegate.profile import DELEGATE_PROFILE
from agents.main.agent import run_reasoner
from agents.main.prompts import build_reasoner_prompt
from agents.main.request import TOP_LEVEL_PROFILE
from capabilities.discovery.models import CapabilityDiscoveryResult
from conversation.models.conversation_models import ConversationContext
from retrieval.evidence import ToolResult
from capabilities.adapters.workspace.checkpoint import add_checkpoint
from tests.fixtures.evidence import selected_evidence


def test_projection_reuses_refs_without_mutating_sources(evidence_factory):
    canonical_id = str(uuid4())
    source = evidence_factory(id=canonical_id).model_dump(mode="json")
    payload = {"evidence": [source], "result": {"evidence": [source], "evidence_ids": [canonical_id]}}
    references = {}
    projected = project_evidence_refs(payload, references)
    assert references == {"ev_1": canonical_id}
    assert projected["evidence"][0]["id"] == "ev_1"
    assert projected["result"]["evidence"][0]["id"] == "ev_1"
    assert projected["result"]["evidence_ids"] == ["ev_1"]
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


@pytest.mark.parametrize("builder", [build_planner_prompt, build_subagent_decision_prompt])
def test_planning_prompts_project_supplied_evidence_ids(builder, agent_state_factory):
    state = agent_state_factory()
    canonical_id = str(uuid4())
    state.inputs.evidence_ids = [canonical_id]
    prompt, _ = builder(state)
    assert prompt.sections_raw["evidence_ids"] == ["ev_1"]
    assert state.evidence_refs == {"ev_1": canonical_id}
    assert state.inputs.evidence_ids == [canonical_id]


def test_prior_conversation_evidence_gets_refs_without_mutating_history(
    agent_state_factory, conversation_tool_exchange_factory, evidence_factory,
):
    canonical_id = str(uuid4())
    source = evidence_factory(id=canonical_id).model_dump(mode="json")
    call, result = conversation_tool_exchange_factory(result_overrides={
        "payload": {"tool_name": "web_search", "evidence": [source]},
    })
    state = agent_state_factory(profile=TOP_LEVEL_PROFILE)
    state.execution_context.conversation_context = ConversationContext(messages=[call, result])
    prompt, _ = build_reasoner_prompt(state)
    messages = prompt.build_messages()
    assert json.loads(messages[-1].content)["evidence"][0]["id"] == "ev_1"
    assert state.evidence_refs == {"ev_1": canonical_id}
    assert result.payload["evidence"][0]["id"] == canonical_id


@pytest.mark.parametrize("persisted", [False, True])
def test_execution_and_storage_use_canonical_ids_while_messages_use_local_refs(
    agent_state_factory, recording_tool_repository, plan_factory, plan_step_factory,
    evidence_factory, monkeypatch, persisted,
):
    canonical_id = str(uuid4())
    state = agent_state_factory(plan=plan_factory(steps=[plan_step_factory(
        tool="memory_lookup_evidence", args={"evidence_ids": ["ev_1"]},
    )]))
    if persisted:
        state.execution_context.roundtrip_id = uuid4()
    state.evidence_refs = {"ev_1": canonical_id}
    seen = []

    def lookup(**kwargs):
        seen.append(kwargs["tool_input"])
        return ToolResult(evidence=[evidence_factory(id=canonical_id)])

    monkeypatch.setattr("agent_runtime.execution.tool_executor.call_tool", lookup)
    run_executor(state)
    assert seen == [{"evidence_ids": [canonical_id]}]
    assert state.gather_tool_results()[-1].evidence[0].id == canonical_id
    assert json.loads(state.reasoner_message_history[-1].content)["evidence"][0]["id"] == "ev_1"
    if persisted:
        record = next(iter(recording_tool_repository.records.values()))
        assert record["input_payload"] == {"evidence_ids": [canonical_id]}
        assert record["evidence"][0].id == canonical_id


def test_unknown_local_reference_is_rejected_before_execution(
    agent_state_factory, plan_factory, plan_step_factory, monkeypatch,
):
    state = agent_state_factory(plan=plan_factory(steps=[plan_step_factory(
        tool="memory_lookup_evidence", args={"evidence_ids": ["ev_999"]},
    )]))
    monkeypatch.setattr("agent_runtime.execution.tool_executor.call_tool", lambda **kwargs: pytest.fail("Must not execute"))
    run_executor(state)
    assert state.direct_tool_results[-1].status == "rejected"
    assert "Unknown evidence reference" in state.direct_tool_results[-1].result["error"]
    assert state.evidence_refs == {}


def test_refs_survive_evidence_filtering(agent_state_factory, plan_factory, plan_step_factory, evidence_factory):
    canonical_id = str(uuid4())
    step = plan_step_factory(tool="web_search")
    state = agent_state_factory(plan=plan_factory(steps=[step]))
    state.direct_tool_results = [ToolResult(tool_name="web_search", plan_step_id=step.db_id, evidence=[evidence_factory(id=canonical_id)])]
    append_execution_messages(state)
    state.direct_tool_results[0] = state.direct_tool_results[0].model_copy(update={"visible_evidence_ids": []})
    state.reasoner_message_history.clear()
    append_execution_messages(state)
    assert len(state.reasoner_message_history) == 2
    assert json.loads(state.reasoner_message_history[-1].content)["evidence"] == []
    assert state.gather_tool_results()[0].evidence[0].id == canonical_id
    assert resolve_evidence_refs({"evidence_ids": ["ev_1"]}, state.evidence_refs) == {"evidence_ids": [canonical_id]}


def test_delegation_uses_independent_parent_and_child_maps(
    agent_state_factory, evidence_factory, plan_factory, plan_step_factory, monkeypatch,
):
    first_id, selected_id = str(uuid4()), str(uuid4())
    parent = agent_state_factory(profile=TOP_LEVEL_PROFILE)
    project_evidence_refs({"evidence_ids": [first_id, selected_id]}, parent.evidence_refs)
    template = agent_state_factory(profile=DELEGATE_PROFILE, execution_context=parent.execution_context)
    parent.available_agent_states = {"delegate": template}
    children = []

    def child_runner(child):
        children.append(child)
        assert child.evidence_refs == {}
        assert child.inputs.evidence_ids == [selected_id]
        assert child.inputs.task == f"Review {selected_id}"
        prompt, _ = build_subagent_decision_prompt(child)
        assert prompt.sections_raw["evidence_ids"] == ["ev_1"]
        assert child.evidence_refs == {"ev_1": selected_id}
        child.direct_tool_results = [ToolResult(evidence=[evidence_factory(id=selected_id)])]
        add_checkpoint.invoke({"relevant_evidence": selected_evidence(selected_id)})
        return child

    monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery", lambda *args, **kwargs: CapabilityDiscoveryResult())
    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: child_runner)
    parent.begin_plan(plan_factory(steps=[plan_step_factory(tool="delegate", args={
        "task": "Review ev_2", "evidence_ids": ["ev_2"],
    })]))
    run_executor(parent)
    assert parent.direct_tool_results[-1].result["relevant_evidence"] == selected_evidence(selected_id)
    assert parent.direct_tool_results[-1].evidence == []
    assert json.loads(parent.reasoner_message_history[-1].content)["result"]["relevant_evidence"] == selected_evidence("ev_2")
    assert children[0].evidence_refs is not parent.evidence_refs
    assert template.evidence_refs == {}


def test_evaluator_resolves_local_selections_to_uuid_results(agent_state_factory, evidence_factory):
    state = agent_state_factory()
    canonical_id = str(uuid4())
    steps = [EvidenceStep(type="test", evidence=[evidence_factory(id=canonical_id)])]
    prompt = build_evaluator_prompt(state, steps)
    assert prompt.sections_raw["evidence"][0]["evidence"][0]["id"] == "ev_1"
    _apply_evaluation(state, EvaluationResult(status="SATISFIED", relevant_evidence=["ev_1"]), steps)
    assert state.result.relevant_evidence_ids == [UUID(canonical_id)]


def test_main_response_resolves_citation_references(agent_state_factory, plan_factory, monkeypatch):
    state = agent_state_factory(profile=TOP_LEVEL_PROFILE)
    canonical_id = str(uuid4())
    state.evidence_refs = {"ev_1": canonical_id}
    monkeypatch.setattr("agents.main.agent.run_decision", lambda *args, **kwargs: DecisionResult(
        plan=plan_factory(steps=[]), status=DecisionStatus.SATISFIED,
        raw_content=json.dumps({"result": [{"content": "A supported answer.", "evidence_ids": ["ev_1"]}]}),
    ))
    run_reasoner(state)
    assert state.reasoner_result.result[0].evidence_ids == [canonical_id]
