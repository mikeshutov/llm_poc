import pytest

from agents.coding.profile import CODING_PROFILE
from agent_runtime.models.agent_profile import AgentDelegationArgs
from agent_runtime.evaluation.prompts.evaluator_schema_prompt import EVALUATOR_SCHEMA
from capabilities.adapters.memories.lookup_evidence import LookupEvidenceArgs
from agents.document_writing.profile import DOCUMENT_WRITING_PROFILE
from agents.research.profile import RESEARCH_PROFILE
from agents.main.prompts import build_reasoner_prompt
from agents.main.request import TOP_LEVEL_PROFILE
from capabilities.adapters.products import search_products
from capabilities.registry.constants import TOOL_CATEGORY_PRODUCTS
from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY, UnknownToolError, build_agent_tool
from capabilities.registry.discovery_metadata import DISCOVERY_METADATA
from capabilities.registry.tools import TOOL_CATEGORIES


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


def test_evidence_arguments_describe_the_references_shown_in_context():
    for model in (AgentDelegationArgs, LookupEvidenceArgs):
        description = model.model_fields["evidence_ids"].description
        assert "references shown in context" in description
    assert "ev_1" in EVALUATOR_SCHEMA


def test_product_filter_guidance_is_on_search_tool_not_category_rules():
    assert "previous conversation context" in search_products.description
    assert "unless the user explicitly overrides" in search_products.description
    assert not TOOL_CATEGORIES[TOOL_CATEGORY_PRODUCTS].rules


def test_coding_tool_describes_artifacts_and_evidence_handoff():
    tool = build_agent_tool(CODING_PROFILE)
    assert "CSV, structured data files, charts, and source-code artifacts" in tool.description
    assert "promotes completed artifacts" in tool.description
    assert "Do not wrap source code in Markdown" in tool.description
    evidence = tool.args_schema.model_json_schema()["properties"]["evidence_ids"]
    assert "available supporting IDs" in evidence["description"]


def test_document_tool_routes_non_document_artifacts_to_coding():
    tool = build_agent_tool(DOCUMENT_WRITING_PROFILE)
    assert "TXT, Markdown (.md), DOCX, and PDF" in tool.description
    assert "CSV, HTML pages, CSS, JavaScript" in tool.description
    assert "the coding agent" in tool.description


def test_research_uses_promotion_instead_of_obsolete_completion_tool():
    assert RESEARCH_PROFILE.required_completion_tools == {"workspace_file_promote"}
    assert "workspace_file_promote" in RESEARCH_PROFILE.tool_names
    assert "file_names containing the final filename" in RESEARCH_PROFILE.planner_instruction
    with pytest.raises(UnknownToolError):
        GLOBAL_TOOL_REGISTRY.get("workspace_file_complete")


@pytest.mark.parametrize("profile", [CODING_PROFILE, DOCUMENT_WRITING_PROFILE])
def test_main_prompt_exposes_artifact_guidance_through_agent_tools(
    profile, agent_state_factory,
):
    state = agent_state_factory(profile=TOP_LEVEL_PROFILE)
    state.available_agent_states = {profile.name: agent_state_factory(profile=profile)}

    prompt, tools = build_reasoner_prompt(state)

    assert profile.description in prompt.build()
    assert profile.name in {tool.name for tool in tools}
    assert "For CSV or other structured data-file generation" not in prompt.rules
