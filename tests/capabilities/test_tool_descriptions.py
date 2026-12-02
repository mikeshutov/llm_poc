from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY
from capabilities.registry.discovery_metadata import DISCOVERY_METADATA


def test_web_tools_distinguish_discovery_from_page_details():
    search = GLOBAL_TOOL_REGISTRY.get("web_search")
    fetch = GLOBAL_TOOL_REGISTRY.get("web_fetch")
    assert "Discovery tool" in search.description
    assert "not the full page content" in search.description
    assert "Use web_fetch" in search.description
    assert "Fetch the detailed content" in fetch.description
    assert "use web_search to discover available pages" in fetch.description
    assert "Discover available public web pages" in DISCOVERY_METADATA["web_search"].description
    assert "Fetch detailed content" in DISCOVERY_METADATA["web_fetch"].description
