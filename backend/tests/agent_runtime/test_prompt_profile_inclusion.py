import pytest

from agent_runtime.evaluation.prompts.evaluator_prompt import build_evaluator_prompt
from agent_runtime.models.agent_prompt import PromptSectionKeys
from agent_runtime.planning.prompts.planner_prompt import build_planner_prompt
from agent_runtime.strategies.react.subagent_prompt import build_subagent_decision_prompt
from agents.main.prompts import build_reasoner_prompt
from agents.main.request import TOP_LEVEL_PROFILE


@pytest.mark.parametrize("stage", ["planner", "react", "evaluator"])
@pytest.mark.parametrize("included", [False, True])
def test_user_profile_inclusion_is_explicit_on_the_agent_profile(
    stage, included, agent_state_factory, user_attribute_factory,
):
    state = agent_state_factory(profile_overrides={"include_user_profile": included})
    profile = state.execution_context.user_profile
    profile.display_name = "Private display name"
    profile.user_attributes.attributes.append(user_attribute_factory(attribute_type="private.attribute"))
    if stage == "planner":
        prompt, _ = build_planner_prompt(state)
        assert ("private.attribute" in prompt.rules) is included
    elif stage == "react":
        prompt, _ = build_subagent_decision_prompt(state)
    else:
        prompt = build_evaluator_prompt(state, [])
    assert (PromptSectionKeys.USER_PROFILE in prompt.sections_raw) is included
    assert ("Private display name" in prompt.build()) is included
    assert ("private.attribute" in prompt.build()) is included
    assert ("Private display name" in str(prompt.build_messages())) is included
    assert profile.display_name == "Private display name"


def test_main_agent_retains_profile_context(agent_state_factory):
    state = agent_state_factory(profile=TOP_LEVEL_PROFILE)
    state.execution_context.user_profile.display_name = "Main user"
    prompt, _ = build_reasoner_prompt(state)
    assert TOP_LEVEL_PROFILE.include_user_profile
    assert "Main user" in str(prompt.build_messages())
