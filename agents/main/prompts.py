from __future__ import annotations

from agent_runtime.models.agent_state import AgentState
from agent_runtime.strategies.react.decision import build_decision_prompt


def build_reasoner_prompt(state: AgentState):
    return build_decision_prompt(
        state,
        instruction=(
            f"{state.agent_profile.planner_instruction}\n\n"
            "You are the main request reasoner. Use available tools or agents to gather the "
            "information needed to answer the user's task. If more work is needed, emit tool "
            "calls. If the task is complete or no useful action remains, emit no tool calls and "
            "return the final answer as Markdown. Use headings, lists, tables, and links when "
            "they improve readability. Ground factual claims, citations, URLs, and generated "
            "document content in evidence produced by the current roundtrip when research or "
            "fresh data is needed. For simple, stable, well-known facts, answer directly when "
            "confident instead of doing unnecessary research. If evidence is required but does "
            "not support a claim, gather more evidence or state that it is unavailable; "
            "do not fill the gap from general knowledge. Do not wrap the Markdown in JSON or "
            "code fences."
        ),
        include_evidence=False,
    )


__all__ = [
    "build_reasoner_prompt",
]
