from __future__ import annotations

from agent_runtime.models.agent_state import AgentState
from agent_runtime.models.agent_prompt import (
    AgentPrompt,
    EvidenceStep,
    PromptSectionKeys,
    build_agent_state_prompt,
)
from agent_runtime.evaluation.prompts.evaluator_schema_prompt import EVALUATOR_SCHEMA


EVALUATOR_INSTRUCTION = (
    "You are an evaluator between planning and synthesis. "
    "Decide whether the current evidence is sufficient to answer the user's stated question or goal. "
    "Do not expand the user's scope or require optional information that was not requested unless absolutely necessary. "
    "Return exactly one JSON object matching the provided schema, with the `status` field set to SATISFIED, PARTIAL_BUT_SUFFICIENT, RETRYABLE, or TERMINAL. "
    "When evidence is sufficient, identify only the evidence IDs that support the answer in relevant_evidence."
)


def build_evaluator_prompt(state: AgentState, evidence: list[EvidenceStep]) -> AgentPrompt:
    include_user_profile = state.agent_profile.include_user_profile
    prompt = AgentPrompt(
        instruction=EVALUATOR_INSTRUCTION,
        user_profile=state.execution_context.user_profile if include_user_profile else None,
        task=state.inputs.task.strip(),
        evidence=evidence,
        schema=EVALUATOR_SCHEMA,
        evidence_refs=state.evidence_refs,
        agent_state=build_agent_state_prompt(state),
    )
    if include_user_profile:
        prompt.include_section(PromptSectionKeys.USER_PROFILE)
    prompt.include_section(PromptSectionKeys.EVIDENCE)
    prompt.include_section(PromptSectionKeys.SCHEMA)
    prompt.include_section(PromptSectionKeys.TASK)
    prompt.include_section(PromptSectionKeys.AGENT_STATE)
    prompt.include_section(PromptSectionKeys.SKILLS)
    return prompt
