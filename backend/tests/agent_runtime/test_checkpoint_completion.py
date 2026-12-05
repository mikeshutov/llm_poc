from uuid import uuid4

import pytest

from agent_runtime.constants import NodeName
from agent_runtime.evaluation.evaluator import _apply_evaluation
from agent_runtime.evaluation.router import evaluator_router
from agent_runtime.execution.tool_executor import run_executor
from agent_runtime.models.agent_profile import AgentExecutionStrategy
from agent_runtime.models.agent_result import AnswerStatus, ExecutionStatus
from agent_runtime.models.decision import DecisionStatus
from agent_runtime.models.evaluation_result import EvaluationResult
from agent_runtime.strategies.plan_execute_evaluate.graph import PlannerExecutorEvaluatorStrategy
from agent_runtime.strategies.plan_execute_evaluate.result_validator import (
    execution_result_router, run_execution_result_validator,
)
from agent_runtime.strategies.react.decision import DecisionResult
from agent_runtime.strategies.react.graph import ReactStrategy
from agents.main import agent as main_reasoner
from agents.main.request import TOP_LEVEL_PROFILE, run_main_request_strategy
from agents.profile_management.profile import PROFILE_MANAGEMENT_PROFILE
from agents.coding.profile import CODING_PROFILE
from agents.delegate.profile import DELEGATE_PROFILE
from agents.document_writing.profile import DOCUMENT_WRITING_PROFILE
from agents.research.profile import RESEARCH_PROFILE
from agent_runtime.planning.prompts.planner_rules import CHECKPOINT_LIFECYCLE_RULE
from capabilities.registry.tools import CHECKPOINT_TOOLS
from retrieval.evidence import ToolResult


@pytest.mark.parametrize("profile", [
    TOP_LEVEL_PROFILE, CODING_PROFILE, DELEGATE_PROFILE, DOCUMENT_WRITING_PROFILE, RESEARCH_PROFILE,
], ids=lambda profile: profile.name)
def test_iterative_profiles_explicitly_enable_checkpoints(profile):
    assert profile.uses_checkpoints
    assert "add_checkpoint" in profile.tool_names
    assert profile.planner_instruction.count(CHECKPOINT_LIFECYCLE_RULE) == 1


@pytest.mark.parametrize("strategy", [AgentExecutionStrategy.REACT, AgentExecutionStrategy.PLANNER_EXECUTOR_EVALUATOR])
def test_final_checkpoint_terminates_strategy_even_on_last_turn(
    checkpoint_state_factory, plan_factory, plan_step_factory, monkeypatch, strategy,
):
    state = checkpoint_state_factory(profile_overrides={"max_turns": 1, "execution_strategy": strategy})
    final_plan = plan_factory(steps=[plan_step_factory(tool="add_checkpoint", args={"task_completed": True})])

    def plan(current):
        current.begin_plan(final_plan)
        return current

    def unexpected(*args, **kwargs):
        pytest.fail("Final checkpoint must terminate without another reasoning/evaluation call")

    if strategy == AgentExecutionStrategy.REACT:
        monkeypatch.setattr("agent_runtime.strategies.react.graph.run_decision", lambda *args, **kwargs: DecisionResult(
            plan=final_plan, status=DecisionStatus.CONTINUE,
        ))
        runner = ReactStrategy()
    else:
        monkeypatch.setattr("agent_runtime.strategies.plan_execute_evaluate.graph.run_planner", plan)
        monkeypatch.setattr("agent_runtime.strategies.plan_execute_evaluate.graph.run_evaluator", unexpected)
        runner = PlannerExecutorEvaluatorStrategy(execute_router=unexpected)

    completed = runner.run(state, thread_id="checkpoint-test")

    assert completed.checkpoints.task_completed
    assert completed.node_states.planner.plan_count == 1
    assert completed.node_states.planner.decision_status == DecisionStatus.SATISFIED
    assert completed.result.answer_status == AnswerStatus.SUCCESS
    assert completed.result.execution_status == ExecutionStatus.SUCCESS
    assert len(completed.reasoner_message_history) == 2


@pytest.mark.parametrize("successful, max_turns", [(True, 1), (True, 20), (False, 20)])
def test_main_final_checkpoint_routes_only_to_response_generation(
    checkpoint_state_factory, main_state_factory, plan_factory, plan_step_factory, monkeypatch,
    successful, max_turns,
):
    state = checkpoint_state_factory(profile=TOP_LEVEL_PROFILE, profile_overrides={"max_turns": max_turns})
    choices = []

    def decide(active, **kwargs):
        choices.append(kwargs.get("tool_choice"))
        assert len(choices) <= 2, "Completion must not re-enter the tool loop"
        if len(choices) == 1:
            args = {"task_completed": True}
            if not successful:
                args["note"] = ""
            return DecisionResult(plan=plan_factory(steps=[plan_step_factory(tool="add_checkpoint", args=args)]),
                                  status=DecisionStatus.CONTINUE)
        return DecisionResult(plan=plan_factory(steps=[]),
                              status=DecisionStatus.SATISFIED if successful else DecisionStatus.BLOCKED,
                              raw_content="Task finished." if successful else "Checkpoint failed.")

    monkeypatch.setattr(main_reasoner, "run_decision", decide)
    main = main_state_factory(execution_context=state.execution_context)
    main.main_agent_state = state
    run_main_request_strategy(main)
    completed = main.main_agent_state

    assert choices == [None, "none" if successful else None]
    assert completed.checkpoints.task_completed is successful
    assert completed.result.answer_status == (AnswerStatus.SUCCESS if successful else AnswerStatus.FAILED)
    assert completed.result.execution_status == (ExecutionStatus.SUCCESS if successful else ExecutionStatus.FAILED)
    assert main.result.agent_result.answer_status == completed.result.answer_status
    assert main.result.agent_result.execution_status == completed.result.execution_status


@pytest.mark.parametrize("status", ["SATISFIED", "PARTIAL_BUT_SUFFICIENT"])
@pytest.mark.parametrize("exhausted", [False, True])
def test_evidence_sufficiency_does_not_bypass_completion_checkpoint(checkpoint_state_factory, status, exhausted):
    state = checkpoint_state_factory()
    if exhausted:
        state.node_states.planner.plan_count = state.max_turns

    _apply_evaluation(state, EvaluationResult(status=status, relevant_evidence=[]), [])

    assert not state.can_complete
    assert state.result.answer_status == (AnswerStatus.FAILED if exhausted else AnswerStatus.PENDING)
    assert evaluator_router(state) == (NodeName.SYNTHESIZE.value if exhausted else NodeName.PLANNER.value)


def test_nonfinal_checkpoint_is_progress_not_empty_execution(
    checkpoint_state_factory, plan_factory, plan_step_factory,
):
    state = checkpoint_state_factory()
    state.begin_plan(plan_factory(steps=[plan_step_factory(tool="add_checkpoint", args={"note": "Made progress"})]))
    state.node_states.planner.no_result_attempts = 1

    run_executor(state)
    run_execution_result_validator(state)

    assert not state.checkpoints.task_completed
    assert state.node_states.planner.no_result_attempts == 0
    assert execution_result_router(state) == NodeName.PLANNER.value


def test_recording_checkpoint_preserves_all_evidence_and_messages(
    checkpoint_state_factory, evidence_factory, plan_factory, plan_step_factory, tool_exchange_factory,
):
    state = checkpoint_state_factory()
    records = [evidence_factory(id=identifier) for identifier in ("selected", "unselected")]
    original = ToolResult(evidence=records)
    state.direct_tool_results = [original]
    history = list(tool_exchange_factory(content="Previously observed evidence"))
    state.reasoner_message_history = list(history)
    state.begin_plan(plan_factory(steps=[plan_step_factory(tool="add_checkpoint", args={
        "relevant_evidence": [{"id": "selected", "relevance": "Useful finding"}],
    })]))

    run_executor(state)

    assert len(state.reasoner_message_history) == 4
    assert all(saved is previous for saved, previous in zip(state.reasoner_message_history, history))
    assert original.visible_evidence_ids is None
    assert original.evidence == records
    assert state.direct_tool_results[0] is original
    assert [item.id for item in state.checkpoints.relevant_evidence] == ["selected"]


def test_direct_return_agents_do_not_require_or_expose_checkpoints(db_agent_factory):
    user_profile = db_agent_factory(user_id="alice", execution_strategy=AgentExecutionStrategy.DIRECT_RETURN).to_agent_profile()
    for profile in (PROFILE_MANAGEMENT_PROFILE, user_profile):
        assert not profile.uses_checkpoints
        assert not profile.tool_names & {tool.name for tool in CHECKPOINT_TOOLS}


def test_sibling_runs_can_each_record_completion_in_the_same_roundtrip(
    checkpoint_state_factory, execution_context_factory, recording_tool_repository, plan_factory, plan_step_factory,
):
    roundtrip_id = uuid4()
    states = [checkpoint_state_factory(execution_context=execution_context_factory(
        conversation_id="checkpoint-test", roundtrip_id=roundtrip_id,
    )) for _ in range(2)]
    for state in states:
        state.begin_plan(plan_factory(steps=[plan_step_factory(tool="add_checkpoint", args={"task_completed": True})]))
        run_executor(state)
        assert state.checkpoints.task_completed
        assert state.result.execution_status == ExecutionStatus.SUCCESS
        assert len(state.reasoner_message_history) == 2
    assert states[0].checkpoints is not states[1].checkpoints
    assert len(recording_tool_repository.records) == 2
