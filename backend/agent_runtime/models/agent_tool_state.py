from __future__ import annotations

from dataclasses import dataclass, field

from retrieval.evidence import ToolResult


@dataclass
class AgentToolState:
    """Execution bookkeeping and local results for one agent's tools."""

    completed_call_count: int = 0
    state_update_cursor: int = 0
    released_call_ids: list[str] = field(default_factory=list)
    direct_results: list[ToolResult] = field(default_factory=list)
    executed_request_signatures: list[str] = field(default_factory=list)
