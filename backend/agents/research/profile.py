from __future__ import annotations

from agent_runtime.models.agent_profile import (
    AgentExecutionStrategy,
    AgentProfile,
    AgentName,
)
from agents.research.prompts import build_research_rules
from agent_runtime.planning.prompts.planner_rules import CHECKPOINT_LIFECYCLE_RULE
from capabilities.registry.tools import CHECKPOINT_TOOLS, MEMORY_TOOLS, WORKSPACE_TOOLS
from capabilities.registry.constants import (
    TOOL_CATEGORY_WEB_SEARCH,
    TOOL_CATEGORY_KNOWLEDGE,
    TOOL_CATEGORY_BOOKS,
    TOOL_CATEGORY_LANGUAGE,
    TOOL_NAME_LOOKUP_EVIDENCE,
    TOOL_NAME_WORKSPACE_FILE_WRITE,
    TOOL_NAME_WORKSPACE_FILE_READ,
    TOOL_NAME_WORKSPACE_FILE_EDIT,
    TOOL_NAME_WORKSPACE_FILE_LIST,
    TOOL_NAME_WORKSPACE_FILE_PROMOTE,
)
from llm.conversation_model_config import MAIN_AGENT_MODEL_SCOPE


_RESEARCH_HANDOFF_TOOL_NAMES = {
    TOOL_NAME_LOOKUP_EVIDENCE,
    TOOL_NAME_WORKSPACE_FILE_WRITE,
    TOOL_NAME_WORKSPACE_FILE_READ,
    TOOL_NAME_WORKSPACE_FILE_EDIT,
    TOOL_NAME_WORKSPACE_FILE_LIST,
    TOOL_NAME_WORKSPACE_FILE_PROMOTE,
}


def build_research_profile() -> AgentProfile:
    return AgentProfile(
        name=AgentName.RESEARCH,
        scope=MAIN_AGENT_MODEL_SCOPE,
        version=13,
        description=(
            "Research a topic by decomposing it into questions, selecting appropriate "
            "sources, gathering and checking evidence, and producing a distilled, source-linked "
            "Markdown research brief from the evidence selected as relevant."
        ),
        allowed_categories={
            TOOL_CATEGORY_WEB_SEARCH,
            TOOL_CATEGORY_KNOWLEDGE,
            TOOL_CATEGORY_BOOKS,
            TOOL_CATEGORY_LANGUAGE,
        },
        static_tools=[
            *CHECKPOINT_TOOLS,
            *(tool for tool in [*MEMORY_TOOLS, *WORKSPACE_TOOLS] if tool.name in _RESEARCH_HANDOFF_TOOL_NAMES),
        ],
        default_available_agent_names={AgentName.DELEGATE},
        execution_strategy=AgentExecutionStrategy.PLANNER_EXECUTOR_EVALUATOR,
        delegatable=True,
        planner_instruction=(
            f"{CHECKPOINT_LIFECYCLE_RULE}\n\n"
            "Plan and execute a rigorous research workflow for the provided topic. "
            "Delegate independent research questions when useful. Give each delegate a focused task, "
            "reconcile its findings, and avoid duplicating completed work. "
            "Deliver a distilled research brief for downstream use without repeating the research.\n\n"
            f"{build_research_rules()}"
        ),
    )


RESEARCH_PROFILE = build_research_profile()
