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

    def record_completed_call(self) -> None:
        self.completed_call_count += 1

    def state_update_is_eligible(self) -> bool:
        return self.completed_call_count - self.state_update_cursor > 1

    def mark_state_update(self) -> None:
        self.state_update_cursor = self.completed_call_count

    def add_direct_result(self, result: ToolResult) -> None:
        self.direct_results.append(result)

    def record_request(self, signature: str) -> None:
        self.executed_request_signatures.append(signature)

    def request_count(self, signature: str) -> int:
        return self.executed_request_signatures.count(signature)

    def release_call_ids(self, call_ids: list[str]) -> None:
        self.released_call_ids = sorted(set(self.released_call_ids).union(call_ids))

    def filter_released(self, results: list[ToolResult]) -> list[ToolResult]:
        released = set(self.released_call_ids)
        return [
            result for result in results
            if str(result.tool_call_id or result.plan_step_id) not in released
        ]
