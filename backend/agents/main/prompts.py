from __future__ import annotations

from agent_runtime.models.agent_state import AgentState
from agent_runtime.strategies.react.decision import build_decision_prompt


def build_reasoner_prompt(state: AgentState):
    return build_decision_prompt(
        state,
        instruction=(
            f"{state.agent_profile.planner_instruction_for(state.prompt_state)}\n\n"
            "You are the main request coordinator. Utilize the provided tools to handle the the user's task. "
            "If more work is needed, emit tool calls. When finished, return the final "
            "answer as Markdown. Use headings, lists, tables, and links when "
            "they improve readability. Ground claims, citations, URLs, and generated "
            "document content in evidence retrieved or stored in agent state."
            "For simple tasks answer directly, for more complicated tasks which may require multiple steps or researching multiple topics or tasks "
            "break down the problem into a plan and store in the state. Then delegate each portion of the problem. "
            "Update the state as work is completed or facts are established."
            "Do not fill the gap from general knowledge. Do not wrap the Markdown in JSON or code fences."
        ),
        include_evidence=False,
    )


__all__ = [
    "build_reasoner_prompt",
]
