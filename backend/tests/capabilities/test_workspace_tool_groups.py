from capabilities.registry.global_registry import AGENT_ONLY_TOOL_NAMES, GLOBAL_TOOL_REGISTRY
from capabilities.registry.tools import (
    TOOL_CATEGORIES,
    FILE_COMMON_TOOLS,
    FILE_MUTATION_TOOLS,
    FILE_PROMOTION_TOOLS,
    FILE_READ_TOOLS,
    FILE_TOOLS,
)
from capabilities.registry.constants import TOOL_CATEGORY_WORKSPACE


def test_workspace_groups_are_disjoint_and_reuse_the_same_tool_definitions():
    reads = {tool.name for tool in FILE_READ_TOOLS}
    edits = {tool.name for tool in FILE_MUTATION_TOOLS}
    promotions = {tool.name for tool in FILE_PROMOTION_TOOLS}
    assert reads == {"file_read", "file_search"}
    assert edits == {"file_write", "file_edit", "file_delete"}
    assert promotions == {"file_promote"}
    assert not (reads & edits or reads & promotions or edits & promotions)
    assert {tool.name for tool in FILE_COMMON_TOOLS} == reads | edits
    assert {tool.name for tool in FILE_TOOLS} == reads | edits | promotions
    assert len(FILE_TOOLS) == 6
    by_name = {tool.name: tool for tool in FILE_TOOLS}
    assert all(by_name[tool.name] is tool for tool in [*FILE_READ_TOOLS, *FILE_MUTATION_TOOLS, *FILE_PROMOTION_TOOLS])


def test_grouping_preserves_registry_access_permissions_and_concurrency():
    assert TOOL_CATEGORIES[TOOL_CATEGORY_WORKSPACE].tools == FILE_READ_TOOLS
    reads = {tool.name for tool in FILE_READ_TOOLS}
    assert not reads & AGENT_ONLY_TOOL_NAMES
    assert {tool.name for tool in [*FILE_MUTATION_TOOLS, *FILE_PROMOTION_TOOLS]} <= AGENT_ONLY_TOOL_NAMES
    for tool in FILE_TOOLS:
        assert GLOBAL_TOOL_REGISTRY.get(tool.name).name == tool.name
        assert GLOBAL_TOOL_REGISTRY.can_run_concurrently(tool.name) == (tool.name in reads)
