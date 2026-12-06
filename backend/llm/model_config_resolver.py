from __future__ import annotations

from llm.conversation_model_config import (
    ConversationModelConfig,
    ConversationModelConfigEntry,
    MAIN_AGENT_MODEL_SCOPE,
    PLANNER_STAGE,
)


def resolve_conversation_model_config(
    entries: list[ConversationModelConfigEntry] | None = None,
) -> ConversationModelConfig:
    selected = None
    for entry in entries or []:
        if entry.agent == MAIN_AGENT_MODEL_SCOPE and entry.stage == PLANNER_STAGE:
            selected = entry
    if selected is not None:
        return ConversationModelConfig(provider=selected.provider, model=selected.model)
    return ConversationModelConfig.build_default()
