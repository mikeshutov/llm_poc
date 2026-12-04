from capabilities.registry.global_registry import AGENT_ONLY_TOOL_NAMES, GLOBAL_TOOL_REGISTRY
from capabilities.registry.tools import (
    TOOL_CATEGORIES,
    WORKSPACE_COMMON_TOOLS,
    WORKSPACE_MUTATION_TOOLS,
    WORKSPACE_PROMOTION_TOOLS,
    WORKSPACE_READ_TOOLS,
    WORKSPACE_TOOLS,
)
from capabilities.registry.constants import TOOL_CATEGORY_WORKSPACE


def test_workspace_groups_are_disjoint_and_reuse_the_same_tool_definitions():
    reads = {tool.name for tool in WORKSPACE_READ_TOOLS}
    edits = {tool.name for tool in WORKSPACE_MUTATION_TOOLS}
    promotions = {tool.name for tool in WORKSPACE_PROMOTION_TOOLS}
    assert reads == {"workspace_file_read", "workspace_file_list"}
    assert edits == {"workspace_file_write", "workspace_file_edit", "workspace_file_delete"}
    assert promotions == {"workspace_file_promote"}
    assert not (reads & edits or reads & promotions or edits & promotions)
    assert {tool.name for tool in WORKSPACE_COMMON_TOOLS} == reads | edits
    assert {tool.name for tool in WORKSPACE_TOOLS} == reads | edits | promotions
    assert len(WORKSPACE_TOOLS) == 6
    by_name = {tool.name: tool for tool in WORKSPACE_TOOLS}
    assert all(by_name[tool.name] is tool for tool in [*WORKSPACE_READ_TOOLS, *WORKSPACE_MUTATION_TOOLS, *WORKSPACE_PROMOTION_TOOLS])


def test_grouping_preserves_registry_access_permissions_and_concurrency():
    assert TOOL_CATEGORIES[TOOL_CATEGORY_WORKSPACE].tools == WORKSPACE_READ_TOOLS
    reads = {tool.name for tool in WORKSPACE_READ_TOOLS}
    assert not reads & AGENT_ONLY_TOOL_NAMES
    assert {tool.name for tool in [*WORKSPACE_MUTATION_TOOLS, *WORKSPACE_PROMOTION_TOOLS]} <= AGENT_ONLY_TOOL_NAMES
    for tool in WORKSPACE_TOOLS:
        assert GLOBAL_TOOL_REGISTRY.get(tool.name).name == tool.name
        assert GLOBAL_TOOL_REGISTRY.can_run_concurrently(tool.name) == (tool.name in reads)
