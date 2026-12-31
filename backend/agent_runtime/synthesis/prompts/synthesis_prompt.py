from conversation.models.context import ConversationContext
from common.markdown_components import definitions_for_evidence
from agent_runtime.models.agent_profile import DEFAULT_SYNTHESIS_INSTRUCTION
from agent_runtime.models.agent_prompt import (
    AgentPrompt,
    EvidenceStep,
    PromptSectionKeys,
    build_agent_state_prompt,
)
from agent_runtime.models.agent_state import AgentState
from agent_runtime.models.main_state import MainState
from agent_runtime.synthesis.prompts.synthesis_rules import build_synthesis_rules
from agent_runtime.synthesis.prompts.synthesis_schema_prompt import SYNTHESIS_SCHEMA


def _build_synthesis_context(state: AgentState | MainState) -> ConversationContext:
    conversation_context = state.execution_context.conversation_context
    return ConversationContext(
        conversation_summary=conversation_context.conversation_summary,
        messages=list(conversation_context.messages),
    )


def _has_tone_preferences(state: AgentState | MainState) -> bool:
    tone = state.execution_context.user_profile.tone
    return tone is not None and bool(tone.model_dump(exclude_none=True))


def _has_profile_information(state: AgentState | MainState) -> bool:
    profile = state.execution_context.user_profile
    return bool(profile.to_prompt_dict(include_tone=False))


def build_synthesis_prompt(evidence: list[EvidenceStep], state: AgentState | MainState) -> AgentPrompt:
    tool_categories = [] if isinstance(state, MainState) else list(state.inputs.tool_category_names)
    prompt = AgentPrompt(
        instruction=(
            DEFAULT_SYNTHESIS_INSTRUCTION
            if isinstance(state, MainState)
            else state.agent_profile.synthesis_instruction
        ),
        conversation_context=_build_synthesis_context(state),
        user_profile=state.execution_context.user_profile,
        rules=build_synthesis_rules(
            tool_categories,
            apply_tone_preferences=_has_tone_preferences(state),
            apply_profile_personalization=_has_profile_information(state),
        ),
        evidence=evidence,
        markdown_components=definitions_for_evidence(evidence),
        schema=SYNTHESIS_SCHEMA,
        task=state.task if isinstance(state, MainState) else state.inputs.task,
        agent_state=(
            build_agent_state_prompt(state.main_agent_state)
            if isinstance(state, MainState) and state.main_agent_state is not None
            else build_agent_state_prompt(state)
        ),
    )
    prompt.include_section(
        PromptSectionKeys.USER_PROFILE,
        metadata={"include_tone": True},
    )
    prompt.include_section(PromptSectionKeys.RULES)
    prompt.include_section(PromptSectionKeys.CONVERSATION_CONTEXT)
    prompt.include_section(PromptSectionKeys.EVIDENCE)
    prompt.include_section(PromptSectionKeys.MARKDOWN_COMPONENTS)
    prompt.include_section(PromptSectionKeys.TASK)
    prompt.include_section(PromptSectionKeys.SCHEMA)
    prompt.include_section(PromptSectionKeys.AGENT_STATE)
    prompt.include_section(PromptSectionKeys.SKILLS)
    return prompt
