from agent_runtime.constants import NodeName

from common.logging.diagnostics.constants import (
    EXECUTION_RESULT_KIND,
    LLM_CALL_KIND,
    PLAN_KIND,
    PROFILE_LOAD_KIND,
    RERANKER_CALL_KIND,
    TOOL_CALL_KIND,
)
from common.logging.diagnostics.models import (
    EvaluatorLogPayload,
    ExecutionResultLogPayload,
    LlmCallLogPayload,
    PlanLogPayload,
    ProfileLoadLogPayload,
    RerankerCallLogPayload,
    SynthesisLogPayload,
    ToolCallLogPayload,
)
from agent_runtime.models.evaluation_result import EVALUATION_STATUS_RETRYABLE


def _build_profile_load_payload(entry: dict) -> dict:
    data = entry.get("data") or entry
    return ProfileLoadLogPayload(
        title=data.get("title") or "User Profile Loaded",
        requested_user_attribute_types=data.get("requested_user_attribute_types") or [],
        loaded_attribute_types=data.get("loaded_attribute_types") or [],
        loaded_attribute_count=data.get("loaded_attribute_count", 0),
        loaded_attributes=data.get("loaded_attributes") or [],
    ).model_dump()


def _build_plan_payload(entry: dict) -> dict:
    data = entry.get("data") or {}
    compact_steps = data.get("steps") or []
    return PlanLogPayload(
        status=entry.get("status") or data.get("planner_status") or "",
        reason=data.get("planner_reason") or "",
        step_plans=data.get("step_plans") or [step.get("tool", "") for step in compact_steps],
        step_hypotheses=data.get("step_hypotheses") or [
            step.get("hypothesis_preview", "") for step in compact_steps
        ],
    ).model_dump()


def _build_synthesis_payload(entry: dict) -> dict:
    data = entry.get("data") or {}
    return SynthesisLogPayload(
        answer_preview=data.get("answer_preview") or [],
        next_question=data.get("next_question") or data.get("next_question_preview") or "",
        relevant_evidence_ids=data.get("relevant_evidence_ids") or [],
    ).model_dump()


def _build_execution_result_payload(entry: dict) -> dict:
    data = entry.get("data") or {}
    return ExecutionResultLogPayload(
        title=data.get("title") or "Execution Result",
        status=data.get("status") or "",
        reason=data.get("reason") or "",
        rejected_call_count=data.get("rejected_call_count") or 0,
    ).model_dump()


def _build_evaluator_payload(entry: dict) -> dict:
    data = entry.get("data") or {}
    return EvaluatorLogPayload(
        status=data.get("status") or entry.get("status") or EVALUATION_STATUS_RETRYABLE,
        relevant_evidence=data.get("relevant_evidence") or [],
        missing_information=data.get("missing_information") or [],
        refined_goal=(data.get("refined_goal") or "").strip(),
        parse_error=data.get("parse_error") or "",
    ).model_dump()


def _build_tool_call_payload(entry: dict) -> dict:
    data = entry.get("data") or {}
    return ToolCallLogPayload(
        step_plan=data.get("step_plan") or entry.get("summary") or "",
        tool_name=entry.get("tool_name") or data.get("tool_name") or "",
        iteration=entry.get("iteration"),
        request=entry.get("request"),
        response=entry.get("response"),
        error=entry.get("error") or "",
        latency_ms=data.get("latency_ms"),
        metadata=entry.get("metadata") or {},
    ).model_dump()


def build_llm_call_payload(entry: dict) -> dict:
    metadata = dict(entry.get("metadata") or {})
    input_object = entry.get(
        "input_object",
        entry.get("input", metadata.get("input", metadata.get("input_object"))),
    )
    output_object = entry.get(
        "output_object",
        entry.get("output", metadata.get("output", metadata.get("output_object"))),
    )
    for key in ("input", "output", "input_object", "output_object"):
        metadata.pop(key, None)
    return LlmCallLogPayload(
        model_scope=entry.get("model_scope") or entry.get("agent") or "",
        model=entry.get("model") or "",
        stage=entry.get("stage") or "",
        callsite=entry.get("callsite") or "",
        input_tokens=entry.get("input_tokens") or 0,
        output_tokens=entry.get("output_tokens") or 0,
        total_tokens=entry.get("total_tokens") or 0,
        cached_input_tokens=entry.get("cached_input_tokens") or 0,
        computed_input_cost=str(entry.get("computed_input_cost") or ""),
        computed_output_cost=str(entry.get("computed_output_cost") or ""),
        computed_total_cost=str(entry.get("computed_total_cost") or ""),
        latency_ms=entry.get("latency_ms"),
        input_object=input_object,
        output_object=output_object,
        metadata=metadata,
    ).model_dump()


def build_log_payload(entry: dict) -> tuple[str, dict]:
    kind = entry.get("kind") or "event"
    if kind == PROFILE_LOAD_KIND:
        payload = _build_profile_load_payload(entry)
    elif kind == PLAN_KIND:
        payload = _build_plan_payload(entry)
    elif kind == NodeName.EVALUATOR.value:
        payload = _build_evaluator_payload(entry)
    elif kind == NodeName.SYNTHESIS.value:
        payload = _build_synthesis_payload(entry)
    elif kind == EXECUTION_RESULT_KIND:
        payload = _build_execution_result_payload(entry)
    elif kind == TOOL_CALL_KIND:
        payload = _build_tool_call_payload(entry)
    elif kind == LLM_CALL_KIND:
        payload = build_llm_call_payload(entry)
    elif kind == RERANKER_CALL_KIND:
        payload = RerankerCallLogPayload.model_validate(entry).model_dump()
    else:
        payload = dict(entry)
        payload.setdefault("title", entry.get("title", "Log Entry"))

    title = str(payload.get("title") or entry.get("title") or entry.get("message") or "Log Entry")
    return title, payload
