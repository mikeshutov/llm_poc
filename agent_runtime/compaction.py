from __future__ import annotations

from typing import Any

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


def prompt_tool_results(results: list[ToolResult]) -> list[ToolResult]:
    """Apply persisted or in-memory visibility without changing audit results."""
    return [
        result if result.visible_evidence_ids is None else ToolResult.model_validate({
            **filter_evidence(result.model_dump(mode="json"), set(result.visible_evidence_ids)),
            "visible_evidence_ids": result.visible_evidence_ids,
        })
        for result in results
    ]
