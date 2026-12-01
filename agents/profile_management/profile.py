from __future__ import annotations

from llm.conversation_model_config import PROFILE_AGENT_MODEL_SCOPE
from personalization.profile.models import UserProfile
from agent_runtime.models.agent_profile import (
    AgentExecutionStrategy,
    AgentProfile,
    AgentName,
)
from capabilities.adapters.profile import (
    update_user_names,
    update_user_tone,
)
from capabilities.adapters.user_attributes import upsert_user_attribute
from capabilities.registry.tools import TOOL_CATEGORIES, CHECKPOINT_TOOLS
from agents.profile_management.prompts import build_profile_management_rules


def build_profile_management_profile(user_profile: UserProfile | None = None) -> AgentProfile:
    static_tools = [update_user_names, update_user_tone, upsert_user_attribute, *CHECKPOINT_TOOLS]

    return AgentProfile(
        name=AgentName.PROFILE_MANAGEMENT,
        scope=PROFILE_AGENT_MODEL_SCOPE,
        version=6,
        description=(
            "Maintain durable user profile fields and attributes. Use this whenever "
            "the user states or hints at preferences, avoidances, interests, or other durable "
            "personal details that should update their user attributes."
        ),
        allowed_categories=set(),
        excluded_categories=set(TOOL_CATEGORIES),
        static_tools=static_tools,
        execution_strategy=AgentExecutionStrategy.DIRECT_RETURN,
        delegatable=False,
        can_delegate_agents=False,
        can_run_concurrently=False,
        planner_instruction=(
            'Maintain durable user profile fields and durable user attributes. '
            'Do not answer the user. '
            'If no profile mutation is needed, return no steps.\n\n'
            f'{build_profile_management_rules()}'
        ),
    )


PROFILE_MANAGEMENT_PROFILE = build_profile_management_profile()
