from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class MarkdownComponentDefinition(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    syntax: str
    description: str
    supported_evidence_types: tuple[str, ...] = ()


MARKDOWN_COMPONENTS: dict[str, MarkdownComponentDefinition] = {
    "cards": MarkdownComponentDefinition(
        name="cards",
        syntax=":cards[scoped_evidence_id,scoped_evidence_id]",
        description=(
            "Render one or more supported evidence records as visual cards. "
            "Use the exact scoped evidence IDs from EVIDENCE, separated by commas."
        ),
        supported_evidence_types=(
            "card_results",
            "magic_card_results",
            "meal",
            "meal_results",
        ),
    ),
}


def supported_components_for_evidence_type(evidence_type: str) -> list[str]:
    return [
        definition.name
        for definition in MARKDOWN_COMPONENTS.values()
        if evidence_type in definition.supported_evidence_types
    ]


def definitions_for_components(component_names: set[str]) -> list[MarkdownComponentDefinition]:
    return [
        definition
        for name, definition in MARKDOWN_COMPONENTS.items()
        if name in component_names
    ]


def definitions_for_evidence(evidence_steps: list[object]) -> list[MarkdownComponentDefinition]:
    component_names: set[str] = set()
    for step in evidence_steps:
        for evidence in getattr(step, "evidence", []):
            component_names.update(getattr(evidence, "supported_components", []))
    return definitions_for_components(component_names)
