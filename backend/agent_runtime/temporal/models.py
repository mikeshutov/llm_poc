from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AgentRequestInput:
    conversation_id: str
    user_id: str
    query: str
    context_limit: int = 5
    geometadata: dict[str, Any] | None = None
    roundtrip_id: str | None = None
    allow_questions: bool = False


@dataclass(frozen=True)
class AgentRequestAgentResult:
    tool_call_ids: list[str]
    relevant_evidence_ids: list[str]
    answer_status: str
    execution_status: str


@dataclass(frozen=True)
class AgentRequestResultBlock:
    content: str
    evidence_ids: list[str]


@dataclass(frozen=True)
class AgentRequestResult:
    agent_result: AgentRequestAgentResult
    result_blocks: list[AgentRequestResultBlock]
    answer: list[str]
    next_question: str
    roundtrip_summary: str
    roundtrip_latency_ms: int | None


@dataclass(frozen=True)
class AgentRequestReference:
    conversation_id: str
    roundtrip_id: str
    execution_id: str
    result: AgentRequestResult | None = None
