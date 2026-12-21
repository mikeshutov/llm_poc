import pytest

from agent_runtime.models.agent_profile import AgentName
from agent_runtime.models.agent_prompt import PromptSectionKeys
from agent_runtime.strategies.react.subagent_prompt import build_subagent_decision_prompt
from agents.main.prompts import build_reasoner_prompt
from agents.main.request import TOP_LEVEL_PROFILE


@pytest.mark.parametrize("name, has_contract", [
    (AgentName.DELEGATE, False),
    ("custom_agent", True),
    (AgentName.DOCUMENT_WRITING, True),
])
def test_only_delegate_omits_redundant_decision_contract(
    agent_profile_factory, agent_state_factory, name, has_contract,
):
    profile = agent_profile_factory(name=name, planner_instruction="Follow the assigned scope.")
    state = agent_state_factory(profile=profile, task="Find supporting sources")

    prompt, _ = build_subagent_decision_prompt(state)

    assert bool(prompt.sections_raw.get(PromptSectionKeys.SCHEMA)) is has_contract
    assert ("OUTPUT CONTRACT" in prompt.build()) is has_contract
    assert "Native tool calls are the authoritative actions." in prompt.instruction
    assert "Follow the assigned scope." in prompt.instruction


def test_main_prompt_keeps_answer_contract_without_extra_policy_block(agent_state_factory):
    state = agent_state_factory(profile=TOP_LEVEL_PROFILE, task="Answer the question")

    prompt, _ = build_reasoner_prompt(state)

    assert "return the final answer as Markdown" in prompt.instruction
    assert "Ground factual claims" in prompt.instruction
    assert "Do not wrap the Markdown in JSON" in prompt.instruction
    rules = prompt.sections_raw[PromptSectionKeys.RULES]
    assert "When a request is underspecified" not in rules
    assert "For prior-conversation questions" not in rules
    assert "use the trailing period ending today" not in rules


@pytest.mark.parametrize("name", [AgentName.REQUEST_ORCHESTRATOR, "custom_coordinator"])
def test_main_prompt_includes_configured_profile_instruction(
    agent_profile_factory, agent_state_factory, name,
):
    instruction = "Use the supplied product catalog as the authoritative source."
    profile = agent_profile_factory(name=name, planner_instruction=instruction)
    state = agent_state_factory(profile=profile, task="Compare the available products")

    prompt, _ = build_reasoner_prompt(state)

    assert not prompt.instruction.startswith("You are a planning agent.")
    assert prompt.instruction.startswith(instruction + "\n\n")
    assert prompt.build_messages()[0].content.count(instruction) == 1
    assert "You are the main request reasoner." in prompt.instruction
    assert "return the final answer as Markdown" in prompt.instruction
    assert profile.planner_instruction == instruction
