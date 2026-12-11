from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent_runtime.planning.tool_wrapper import build_tools
from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY, register_agent_tools
from agent_runtime.tool_manager import ToolManager
import agent_runtime.tool_manager as tool_manager_module
from agent_runtime.execution.tool_executor import run_executor
from agents.document_writing.profile import DOCUMENT_WRITING_PROFILE, DocumentWritingDelegationArgs
from capabilities.discovery.models import AvailableAgent, CapabilityDiscoveryResult
from capabilities.registry.constants import TOOL_NAME_ADD_CHECKPOINT
from capabilities.registry.tools import CHECKPOINT_TOOLS


def test_agent_tool_receives_explicit_task_and_normalizes_evidence(
    plan_factory,
    plan_step_factory,
    agent_profile_factory,
    monkeypatch,
    agent_state_factory,
) -> None:
    parent = agent_state_factory(profile=agent_profile_factory(name="parent", scope="main_agent"))
    seen = []

    def run_child(state):
        seen.append(state)
        return state

    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: run_child)
    step = plan_step_factory(
        id="E1", tool="document_writing", plan="Expected outcome",
        hypothesis="Expected outcome",
        args={"task": "Create a document.", "evidence_ids": ["ev-1", " ev-1 ", "ev-2"]},
    )
    parent.node_states.planner.plan = plan_factory(steps=[step])
    run_executor(parent)
    result = parent.direct_tool_results[0]
    assert seen[0].inputs.task == "Create a document."
    assert seen[0].inputs.evidence_ids == ["ev-1", "ev-2"]
    assert parent.substates == {seen[0].execution.id: seen[0]}
    assert not result.result.get("error")


def test_agent_delegation_tool_keeps_explicit_task_schema() -> None:
    tool = build_tools([GLOBAL_TOOL_REGISTRY.get(DOCUMENT_WRITING_PROFILE.name)])[0]

    assert list(tool.args_schema.model_fields) == ["parameters", "hypothesis", "evaluation_fields"]
    assert tool.args_schema.model_fields["parameters"].annotation is DocumentWritingDelegationArgs


def test_agent_delegation_tool_accepts_evidence_ids() -> None:
    tool = build_tools([GLOBAL_TOOL_REGISTRY.get(DOCUMENT_WRITING_PROFILE.name)])[0]

    parsed = tool.args_schema.model_fields["parameters"].annotation.model_validate({
        "task": "Create a research paper.",
        "evidence_ids": ["evidence-1", "evidence-1", "  evidence-2  "],
    })

    assert parsed.task == "Create a research paper."
    assert parsed.evidence_ids == ["evidence-1", "evidence-1", "  evidence-2  "]


def test_registered_agent_tools_honor_delegation_policy(agent_profile_factory, agent_state_factory) -> None:
    parent = agent_state_factory(
        profile=agent_profile_factory(
            name="coordinator",
            scope="main_agent",
            default_available_agent_names={"default_agent"},
        ),
    )
    register_agent_tools([
        parent.agent_profile,
        agent_profile_factory(name="default_agent"),
        agent_profile_factory(name="undiscovered_agent"),
        agent_profile_factory(name="blocked_agent", delegatable=False),
    ])
    parent.inputs.discovered_capabilities = CapabilityDiscoveryResult(
        agents=[AvailableAgent(agent="default_agent")]
    )

    visible = ToolManager().get_eligible_agent_tools(parent)

    assert [tool.name for tool in visible] == ["default_agent"]


def test_non_delegating_agent_exposes_no_delegation_targets(
    agent_profile_factory,
    agent_state_factory,
) -> None:
    parent = agent_state_factory(
        profile=agent_profile_factory(
            name="leaf",
            scope="main_agent",
            can_delegate_agents=False,
        ),
    )
    register_agent_tools([agent_profile_factory(name="other", scope="main_agent")])

    assert ToolManager().get_eligible_agent_tools(parent) == []


def test_checkpoint_tool_ignores_non_tool_context(agent_profile_factory, agent_state_factory, monkeypatch) -> None:
    monkeypatch.setattr(tool_manager_module, "CHECKPOINT_TOOL_TOKEN_THRESHOLD", 100)
    state = agent_state_factory(profile=agent_profile_factory(static_tools=list(CHECKPOINT_TOOLS)))
    state.reasoner_message_history = [HumanMessage(content="context " * 500)]

    visible, _ = ToolManager().get_eligible_tools_with_rules(state)

    assert TOOL_NAME_ADD_CHECKPOINT not in {tool.name for tool in visible}


def test_checkpoint_tool_is_exposed_after_tool_context_threshold(agent_profile_factory, agent_state_factory, monkeypatch) -> None:
    monkeypatch.setattr(tool_manager_module, "CHECKPOINT_TOOL_TOKEN_THRESHOLD", 100)
    state = agent_state_factory(
        profile=agent_profile_factory(static_tools=list(CHECKPOINT_TOOLS)),
    )
    state.reasoner_message_history = [
        AIMessage(content="", tool_calls=[{
            "id": str(uuid4()),
            "type": "tool_call",
            "name": "some_tool",
            "args": {"query": "tool call " * 100},
        }]),
        ToolMessage(
            content="tool response " * 100,
            tool_call_id=str(uuid4()),
            name="some_tool",
        ),
    ]

    visible, _ = ToolManager().get_eligible_tools_with_rules(state)

    assert TOOL_NAME_ADD_CHECKPOINT in {tool.name for tool in visible}


def test_delegated_agent_execution_rejects_self_delegation(
    plan_factory,
    plan_step_factory,
    agent_profile_factory,
    agent_state_factory,
) -> None:
    parent = agent_state_factory(
        profile=agent_profile_factory(name="coordinator", scope="main_agent"),
    )
    step = plan_step_factory(
        id="E1",
        tool="coordinator",
        plan="Delegate this task.",
        args={"task": "Delegate this task."},
    )

    register_agent_tools([parent.agent_profile])
    parent.node_states.planner.plan = plan_factory(steps=[step])
    run_executor(parent)
    result = parent.direct_tool_results[0]

    assert result.result["status"] == "rejected"
    assert "not allowed" in result.result["error"]
