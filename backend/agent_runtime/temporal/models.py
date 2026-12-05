from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AgentRequestInput:
    conversation_id: str
    user_id: str
    query: str
    context_limit: int = 5
    geometadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class AgentRequestReference:
    conversation_id: str
    roundtrip_id: str
    execution_id: str
    result: dict[str, Any] | None = None
