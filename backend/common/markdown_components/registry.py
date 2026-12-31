from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class MarkdownComponentDefinition(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    syntax: str
    description: str


class MarkdownComponentName(StrEnum):
    CARDS = "cards"


MARKDOWN_COMPONENTS: dict[MarkdownComponentName, MarkdownComponentDefinition] = {
    MarkdownComponentName.CARDS: MarkdownComponentDefinition(
        name=MarkdownComponentName.CARDS,
        syntax=":cards[scoped_evidence_id,scoped_evidence_id]",
        description=(
            "Render one or more supported evidence records as visual cards. "
            "Use the exact scoped evidence IDs from EVIDENCE, separated by commas."
        ),
    ),
}


def definitions_for_components(component_names: Iterable[str]) -> list[MarkdownComponentDefinition]:
    definitions: list[MarkdownComponentDefinition] = []
    for name in component_names:
        try:
            component_name = MarkdownComponentName(name)
        except ValueError:
            continue
        definitions.append(MARKDOWN_COMPONENTS[component_name])
    return definitions


def definitions_for_evidence(evidence_steps: list[object]) -> list[MarkdownComponentDefinition]:
    component_names: set[str] = set()
    for step in evidence_steps:
        for evidence in getattr(step, "evidence", []):
            component_names.update(getattr(evidence, "supported_components", []))
    return definitions_for_components(component_names)
