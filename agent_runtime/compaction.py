from __future__ import annotations


def should_compact_tool(tool_name: str) -> bool:
    """Canonical policy for both persisted records and active history."""
    from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY, UnknownToolError

    try:
        tool = GLOBAL_TOOL_REGISTRY.get(tool_name)
    except UnknownToolError:
        return False
    metadata = getattr(tool, "metadata", None) or {}
    return bool(getattr(tool, "compactable", metadata.get("compactable", True)))


__all__ = [
    "should_compact_tool",
]
