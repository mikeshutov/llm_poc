from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID


@dataclass(frozen=True)
class NodeLog:
    id: UUID
    scope_type: str
    scope_id: UUID
    sequence: int
    node_name: str
    stage: str
    event_type: str
    level: str
    message: str
    payload: dict[str, Any]
    duration_ms: int | None
    correlation_id: UUID | None
    created_at: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", dict(self.payload) if isinstance(self.payload, dict) else {})
