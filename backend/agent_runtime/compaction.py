from __future__ import annotations

from typing import Any

from common.constants import JSON_MODE
from retrieval.evidence import ToolResult


def filter_evidence(value: Any, visible_ids: set[str] | None) -> Any:
    """Project evidence occurrences without modifying the stored source payload."""
    if visible_ids is None:
        return value
    if isinstance(value, list):
        return [filter_evidence(item, visible_ids) for item in value]
    if not isinstance(value, dict):
        return value
    projected = {}
    for key, items in value.items():
        if key == "evidence" and isinstance(items, list):
            items = [item for item in items
                     if not isinstance(item, dict) or str(item.get("id", "")) in visible_ids]
        projected[key] = filter_evidence(items, visible_ids)
    return projected


def tool_result_for_prompt(result: ToolResult) -> ToolResult:
    """Hide unselected evidence before prompt serialization, preserving audit data.

    None means the result has not been reviewed, so all evidence remains visible.
    An empty list hides all evidence; otherwise only the selected IDs remain,
    including in nested evidence lists. The source result is never modified.
    """
    if result.visible_evidence_ids is None:
        return result
    return ToolResult.model_validate({
        **filter_evidence(result.model_dump(mode=JSON_MODE), set(result.visible_evidence_ids)),
        "visible_evidence_ids": result.visible_evidence_ids,
    })
