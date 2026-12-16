from __future__ import annotations

import re
from typing import Any


EVIDENCE_ID_FIELDS = frozenset({
    "evidence_ids",
    "relevant_evidence_ids",
    "relevant_evidence",
    "used_evidence_ids",
    "retain_evidence_ids",
})
LOCAL_REFERENCE = re.compile(r"\bev_\d+\b")
UUID_REFERENCE = re.compile(r"\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b")


def render_evidence_refs(value: Any, references: dict[str, str]) -> Any:
    """Render known IDs without registering references supplied by the model."""
    by_id = {identifier: reference for reference, identifier in references.items()}

    def visit(item: Any) -> Any:
        if isinstance(item, dict):
            return {key: visit(child) for key, child in item.items()}
        if isinstance(item, list):
            return [visit(child) for child in item]
        if isinstance(item, str):
            return by_id.get(item, UUID_REFERENCE.sub(lambda match: by_id.get(match.group(), match.group()), item))
        return item

    return visit(value)


def project_evidence_refs(value: Any, references: dict[str, str]) -> Any:
    """Project evidence IDs for one agent without changing canonical source data."""
    by_id = {identifier: reference for reference, identifier in references.items()}

    def reference(identifier: str) -> str:
        if identifier in references or LOCAL_REFERENCE.fullmatch(identifier):
            return identifier
        if identifier not in by_id:
            index = len(references) + 1
            while f"ev_{index}" in references:
                index += 1
            local_id = f"ev_{index}"
            references[local_id] = identifier
            by_id[identifier] = local_id
        return by_id[identifier]

    def visit(item: Any, field: str = "") -> Any:
        if isinstance(item, dict):
            return {
                key: reference(child) if field in {"evidence", "relevant_evidence"} and key == "id" and isinstance(child, str)
                else visit(child, key)
                for key, child in item.items()
            }
        if isinstance(item, list):
            if field in EVIDENCE_ID_FIELDS:
                return [visit(identifier, field) if isinstance(identifier, dict) else reference(str(identifier)) for identifier in item]
            return [visit(child, field) for child in item]
        return item

    return render_evidence_refs(visit(value), references)


def resolve_evidence_refs(value: Any, references: dict[str, str]) -> Any:
    """Resolve model selections before execution, persistence, or citation lookup."""
    def identifier(value: str) -> str:
        if value in references:
            return references[value]
        if LOCAL_REFERENCE.fullmatch(value):
            raise ValueError(f"Unknown evidence reference '{value}' for this agent.")
        return value

    def visit(item: Any, field: str = "") -> Any:
        if isinstance(item, dict):
            return {
                key: identifier(child) if field == "relevant_evidence" and key == "id" and isinstance(child, str)
                else visit(child, key)
                for key, child in item.items()
            }
        if isinstance(item, list):
            if field in EVIDENCE_ID_FIELDS:
                return [visit(value, field) if isinstance(value, dict) else identifier(str(value)) for value in item]
            return [visit(child, field) for child in item]
        if isinstance(item, str) and field in {"note", "task", "relevance"}:
            return LOCAL_REFERENCE.sub(lambda match: references.get(match.group(), match.group()), item)
        return item

    return visit(value)
