import json
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest

from agent_runtime.evaluation import evaluator
from agent_runtime.models.agent_result import AnswerStatus, ExecutionStatus
from agent_runtime.models.evaluation_result import (
    EVALUATION_STATUS_RETRYABLE,
    EVALUATION_STATUS_SATISFIED,
)
from retrieval.evidence import ToolResult


@pytest.mark.parametrize("gate", [True, False, None, "unavailable"])
@pytest.mark.parametrize("with_evidence", [True, False])
def test_completion_fast_path_and_llm_apply_the_same_evaluation_state(
    gate, with_evidence, agent_state_factory, evidence_factory, llm_factory, monkeypatch,
):
    identifiers = [str(uuid4()), str(uuid4())] if with_evidence else []
    source_ids = [*identifiers, *identifiers[:1], "not-a-uuid"] if with_evidence else []
    llm = llm_factory(json.dumps({
        "status": EVALUATION_STATUS_SATISFIED,
        "relevant_evidence": source_ids,
    }))
    state = agent_state_factory(llm=llm)
    state.direct_tool_results = [ToolResult(
        tool_name="web_search", tool_call_id=uuid4(),
        evidence=[evidence_factory(id=identifier) for identifier in source_ids],
    )]
    state.result = state.result.copy(
        answer_status=AnswerStatus.FAILED,
        execution_status=ExecutionStatus.PARTIAL,
        relevant_evidence_ids=[uuid4()],
    )
    state.node_states.evaluator.evaluation_status = EVALUATION_STATUS_RETRYABLE
    state.node_states.evaluator.missing_information = ["Outdated gap"]
    gate_check = Mock(return_value=gate)
    if gate == "unavailable":
        gate_check.side_effect = RuntimeError("Completion provider unavailable")
    apply = Mock(wraps=evaluator._apply_evaluation)
    build_llm = Mock(return_value=llm)
    record_usage = Mock()
    log = Mock()
    monkeypatch.setattr(evaluator, "try_completion_evaluation", gate_check)
    monkeypatch.setattr(evaluator, "_apply_evaluation", apply)
    monkeypatch.setattr(evaluator, "build_llm_for_stage", build_llm)
    monkeypatch.setattr(evaluator, "record_llm_call", record_usage)
    monkeypatch.setattr(evaluator, "record_node_log", log)

    result = evaluator.run_evaluator(state)

    assert result is state
    apply.assert_called_once()
    assert apply.call_args.args[0] is state
    assert state.result.answer_status == AnswerStatus.SUCCESS
    assert state.result.execution_status == ExecutionStatus.PARTIAL
    assert state.result.relevant_evidence_ids == [UUID(identifier) for identifier in identifiers]
    assert state.node_states.evaluator.evaluation_status == EVALUATION_STATUS_SATISFIED
    assert state.node_states.evaluator.missing_information == []
    gate_check.assert_called_once()
    assert gate_check.call_args.args[0] is state
    if gate is True:
        build_llm.assert_not_called()
        record_usage.assert_not_called()
        assert llm.prompts == []
    else:
        build_llm.assert_called_once()
        record_usage.assert_called_once()
        assert len(llm.prompts) == 1
    if gate == "unavailable":
        assert any(call.kwargs.get("stage") == "completion_gate" for call in log.call_args_list)
    assert log.call_args.kwargs["payload"]["data"]["relevant_evidence"] == identifiers
