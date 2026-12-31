from uuid import uuid4

from common.markdown_components import definitions_for_evidence
from capabilities.registry.tools import get_tool_supported_components
from agent_runtime.models.agent_prompt import AgentPrompt, EvidenceStep, PromptSectionKeys
from retrieval.evidence import EvidenceView, ToolResult
from retrieval.evidence_store import build_evidence_bundle_from_tool_results


def test_tool_declares_supported_components() -> None:
    assert get_tool_supported_components("games_search_cards") == ("cards",)


def test_evidence_does_not_infer_components_from_its_type() -> None:
    evidence = EvidenceView(type="magic_card_results")

    assert evidence.supported_components == []


def test_tool_components_are_added_during_evidence_normalization() -> None:
    evidence = EvidenceView(type="magic_card_results", id="c1_r1_e1")
    bundle = build_evidence_bundle_from_tool_results([
        ToolResult(
            tool_name="games_search_cards",
            tool_call_id=uuid4(),
            evidence=[evidence],
        )
    ])

    assert next(iter(bundle.evidence_by_id.values())).supported_components == ["cards"]


def test_prompt_includes_only_components_supported_by_evidence() -> None:
    evidence = EvidenceView(
        type="magic_card_results",
        id="c1_r1_e1",
        supported_components=["cards"],
    )
    step = EvidenceStep(type="cards", evidence=[evidence])
    prompt = AgentPrompt(
        instruction="Synthesize the answer.",
        markdown_components=definitions_for_evidence([step]),
    )
    prompt.include_section(PromptSectionKeys.MARKDOWN_COMPONENTS)

    sections = prompt.sections_raw

    assert sections[PromptSectionKeys.MARKDOWN_COMPONENTS][0]["name"] == "cards"
    assert sections[PromptSectionKeys.MARKDOWN_COMPONENTS][0]["syntax"] == ":cards[scoped_evidence_id,scoped_evidence_id]"


def test_prompt_omits_component_definitions_when_evidence_supports_none() -> None:
    prompt = AgentPrompt(instruction="Synthesize the answer.")
    prompt.include_section(PromptSectionKeys.MARKDOWN_COMPONENTS)

    assert PromptSectionKeys.MARKDOWN_COMPONENTS not in prompt.sections_raw


def test_evidence_public_payload_keeps_scoped_id_without_canonical_id() -> None:
    evidence = EvidenceView(
        id="c1_r1_e1",
        canonical_id="9d3d3e8d-3b69-4d28-9b5e-2e4b7dbd3a10",
        type="magic_card_results",
    )

    payload = evidence.model_dump(mode="json")

    assert payload["id"] == "c1_r1_e1"
    assert "canonical_id" not in payload
