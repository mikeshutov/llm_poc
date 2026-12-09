from __future__ import annotations


from agents.main.request import TOP_LEVEL_PROFILE, initialize_request_agent_state
from agent_runtime.models.agent_question import QUESTION_TOOL_NAME


def test_top_level_profile_is_owned_by_main_request_strategy() -> None:
    assert TOP_LEVEL_PROFILE.name == "request_orchestrator"


def test_top_level_profile_exposes_static_capabilities() -> None:
    assert {tool.name for tool in TOP_LEVEL_PROFILE.static_tools} == {
        "discover_capabilities",
        "math_calculate",
        "user_management",
        "add_checkpoint",
        QUESTION_TOOL_NAME,
    }


def test_question_tool_is_injected_only_for_question_enabled_requests(
    main_state_factory,
    execution_context_factory,
) -> None:
    disabled = main_state_factory(
        task="No questions",
        execution_context=execution_context_factory(allow_questions=False),
        agent_profiles=[],
    )
    enabled = main_state_factory(
        task="Questions allowed",
        execution_context=execution_context_factory(allow_questions=True),
        agent_profiles=[],
    )

    initialize_request_agent_state(disabled)
    initialize_request_agent_state(enabled)

    assert QUESTION_TOOL_NAME not in disabled.main_agent_state.agent_profile.tool_names
    assert QUESTION_TOOL_NAME in enabled.main_agent_state.agent_profile.tool_names
    assert QUESTION_TOOL_NAME in TOP_LEVEL_PROFILE.tool_names
