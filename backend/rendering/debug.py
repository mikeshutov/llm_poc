from pydantic import BaseModel, Field

from agent_runtime.constants import NodeName
from agent_runtime.models.evaluation_result import EVALUATION_STATUS_RETRYABLE


PROFILE_LOAD_KIND = "profile_load"
PLAN_KIND = "plan"
TOOL_CALL_KIND = "tool_call"
EXECUTION_RESULT_KIND = "execution_result"
LLM_CALL_KIND = "llm_call"
RERANKER_CALL_KIND = "reranker_call"


class ProfileLoadLogPayload(BaseModel):
    title: str = "User Profile Loaded"
    requested_user_attribute_types: list[str] = Field(default_factory=list)
    loaded_attribute_types: list[str] = Field(default_factory=list)
    loaded_attribute_count: int = 0
    loaded_attributes: list[dict] = Field(default_factory=list)


class PlanLogPayload(BaseModel):
    title: str = "Plan Generated"
    status: str = ""
    reason: str = ""
    step_plans: list[str] = Field(default_factory=list)
    step_hypotheses: list[str] = Field(default_factory=list)


class SynthesisLogPayload(BaseModel):
    title: str = "Synthesis"
    answer_preview: list[str] = Field(default_factory=list)
    next_question: str = ""
    relevant_evidence_ids: list[str] = Field(default_factory=list)


class ExecutionResultLogPayload(BaseModel):
    title: str = "Execution Result"
    status: str = ""
    reason: str = ""
    rejected_call_count: int = 0


class EvaluatorLogPayload(BaseModel):
    title: str = "Evaluation"
    status: str = EVALUATION_STATUS_RETRYABLE
    relevant_evidence: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    refined_goal: str = ""
    parse_error: str = ""


class ToolCallLogPayload(BaseModel):
    title: str = "Tool Call"
    step_plan: str = ""
    tool_name: str = ""
    iteration: int | None = None
    request: object | None = None
    response: object | None = None
    error: str = ""
    latency_ms: int | None = None
    metadata: dict = Field(default_factory=dict)


class LlmCallLogPayload(BaseModel):
    title: str = "LLM Call"
    model_scope: str = ""
    model: str = ""
    stage: str = ""
    callsite: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_input_tokens: int = 0
    computed_input_cost: str = ""
    computed_output_cost: str = ""
    computed_total_cost: str = ""
    latency_ms: int | None = None
    input_object: object | None = None
    output_object: object | None = None
    metadata: dict = Field(default_factory=dict)


class RerankerCallLogPayload(BaseModel):
    title: str = "Reranker"
    model: str = ""
    query_preview: str = ""
    query_length: int = 0
    candidate_ids: list[str] = Field(default_factory=list)
    result_ids: list[str] = Field(default_factory=list)
    scores: list[dict] = Field(default_factory=list)
    candidate_count: int = 0
    limit: int | None = None
    evidence_lengths: list[int] = Field(default_factory=list)
    batch_size: int | None = None
    latency_ms: int | None = None
    error: str = ""



def debug_render_message(content, content_title: str) -> None:
    import streamlit as st

    with st.chat_message("assistant", avatar=":material/edit:"):
        with st.expander(content_title):
            if isinstance(content, (dict, list)):
                st.json(content, expanded=False)
            else:
                st.code(str(content), language="text")


def _build_profile_load_payload(entry: dict) -> dict:
    # fetch_trace_messages_for_roundtrip already unwraps node_log.payload[data]
    # before handing entries to the renderer. Keep accepting the wrapped shape
    # for callers that provide raw log payloads, but use the entry itself when
    # the profile fields are already at the top level.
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


def _build_llm_call_payload(entry: dict) -> dict:
    metadata = dict(entry.get("metadata") or {})
    input_object = entry.get(
        "input_object",
        entry.get("input", metadata.get("input", metadata.get("input_object"))),
    )
    output_object = entry.get(
        "output_object",
        entry.get("output", metadata.get("output", metadata.get("output_object"))),
    )
    # These compact diagnostics are promoted to top-level fields below;
    # retaining them in metadata only duplicates the rendered payload.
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


def _build_log_payload(entry: dict) -> tuple[str, dict]:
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
        payload = _build_llm_call_payload(entry)
    elif kind == RERANKER_CALL_KIND:
        payload = RerankerCallLogPayload.model_validate(entry).model_dump()
    else:
        payload = dict(entry)
        payload.setdefault("title", entry.get("title", "Log Entry"))

    title = str(
        payload.get("title")
        or entry.get("title")
        or entry.get("message")
        or "Log Entry"
    )
    return title, payload


def _render_log_entries(entries: list[dict]) -> None:
    import streamlit as st

    for index, entry in enumerate(entries):
        title, payload = _build_log_payload(entry)
        message = str(entry.get("message") or "").strip()
        sequence = entry.get("sequence")
        stage = entry.get("stage") or ""
        level = entry.get("level") or "info"
        context = " | ".join(
            part for part in [
                f"#{sequence}" if sequence is not None else "",
                entry.get("node_name") or "",
                stage,
                level,
            ] if part
        )
        if message:
            context = f"{context} - {message}" if context else message
        st.markdown(f"**{title}**" + (f" · {context}" if context else ""))
        st.json(payload, expanded=False)
        if index < len(entries) - 1:
            st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)


def render_agent_logs(agent_logs: dict[str, list[dict]] | None) -> None:
    import streamlit as st

    if not agent_logs:
        return
    entries = [entry for grouped in agent_logs.values() for entry in grouped]
    entries.sort(key=lambda entry: (entry.get("sequence", 0), entry.get("node_name", "")))
    with st.expander(f"Roundtrip log ({len(entries)} entries)"):
        _render_log_entries(entries)
