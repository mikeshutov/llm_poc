from pydantic import BaseModel, Field

from agent_runtime.models.evaluation_result import EVALUATION_STATUS_RETRYABLE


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
