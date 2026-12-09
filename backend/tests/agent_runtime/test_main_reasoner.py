from __future__ import annotations


from capabilities.registry.global_registry import register_agent_tools, GLOBAL_TOOL_REGISTRY
from agent_runtime.tool_manager import ToolManager

import pytest

from agent_runtime.models.agent_execution_context import AgentExecutionContext
from agent_runtime.context import bind_agent_context
from capabilities.discovery.models import AvailableAgent, AvailableTool, CapabilityDiscoveryResult
from capabilities.discovery.discover_capabilities_tool import (
    CAPABILITY_DISCOVERY_TOOL,
)
from agents.profile_management.profile import build_profile_management_profile
from agents.main.agent import MainReasonerStrategy
from agent_runtime.execution.message_history import append_execution_messages
from agents.main import agent as main_reasoner
from agent_runtime.models.decision import DecisionStatus
from agent_runtime.models.agent_result import AnswerStatus, ExecutionStatus
from agent_runtime.strategies.react.decision import DecisionResult
from agent_runtime.models.agent_prompt import EvidenceStep
from agent_runtime.models.synthesized_result import SynthesisResultBlock
from retrieval.evidence import ToolResult
from retrieval.evidence import EvidenceUrl
from agents.main.request import _normalize_generated_file_links
from agents.main.request import TOP_LEVEL_PROFILE
from agents.main.request import run_main_request_strategy
from agents.delegate.profile import DELEGATE_PROFILE


def test_request_strategy_preserves_registered_agent_tools(
    main_state_factory, agent_profile_factory, monkeypatch,
):
    profiles = [
        build_profile_management_profile(),
        DELEGATE_PROFILE,
        agent_profile_factory(name="discovered_helper"),
    ]
    state = main_state_factory(task="Answer the request", agent_profiles=profiles)
    agents = {profile.name: GLOBAL_TOOL_REGISTRY.get(profile.name) for profile in profiles}

    def run(self, active, *, thread_id):
        assert active.substates == {}
        visible = {tool.name: tool for tool in ToolManager().get_eligible_agent_tools(active)}
        assert all(visible[name] is tool for name, tool in agents.items() if tool.agent_profile.delegatable)
        return active

    monkeypatch.setattr(MainReasonerStrategy, "run", run)

    run_main_request_strategy(state)

    assert state.agent_profiles == profiles
    assert all(GLOBAL_TOOL_REGISTRY.get(name) is tool for name, tool in agents.items())


def test_normalize_generated_file_links_uses_file_evidence_url(evidence_factory) -> None:
    evidence = evidence_factory(
        type="file",
        data={
            "title": "report.pdf",
            "urls": [EvidenceUrl(url="/app/static/files/anonymous/report.pdf")],
        })
    blocks = _normalize_generated_file_links(
        [SynthesisResultBlock(content="[Download](sandbox:/mnt/data/report.pdf)")],
        [EvidenceStep(type="file", evidence=[evidence])],
    )

    assert blocks[0].content == "[Download](/app/static/files/anonymous/report.pdf)"


def test_normalize_generated_file_links_replaces_app_static_file_links(evidence_factory) -> None:
    evidence = evidence_factory(
        type="file",
        data={
            "title": "chart.png",
            "urls": [EvidenceUrl(url="/app/static/files/user-123/chart.png")],
        })
    blocks = _normalize_generated_file_links(
        [SynthesisResultBlock(content="[Download](sandbox:/app/static/files/user-123/chart.png)")],
        [EvidenceStep(type="file", evidence=[evidence])],
    )

    assert blocks[0].content == "[Download](/app/static/files/user-123/chart.png)"


def test_normalize_generated_file_links_removes_unverified_sandbox_urls() -> None:
    blocks = _normalize_generated_file_links(
        [SynthesisResultBlock(content="[Download](sandbox:/mnt/data/report.html)")],
        [],
    )

    assert blocks[0].content == "[Download]"


def test_main_reasoner_loops_until_final_structured_answer(
    plan_factory,
    plan_step_factory,
    agent_profile_factory,
    agent_state_factory,
    monkeypatch,
) -> None:
    state = agent_state_factory(
        profile=agent_profile_factory(name="request_orchestrator", scope="main_agent", max_turns=3),
        task="Find the answer",
        execution_context=AgentExecutionContext.new(),
        llm=object(),
    )
    calls = []
    plan = plan_factory(steps=[plan_step_factory(id="E1", plan="Look it up", tool="lookup", args={})])

    def fake_reasoner(*args, **kwargs):
        calls.append("reasoner")
        if len(calls) == 1:
            return DecisionResult(plan=plan, status=DecisionStatus.CONTINUE)
        return DecisionResult(
            plan=plan_factory(steps=[]),
            status=DecisionStatus.SATISFIED,
            raw_content='{"result":[{"content":"final answer","evidence_ids":[]}],"next_question":"","roundtrip_summary":"done"}',
        )

    monkeypatch.setattr(main_reasoner, "run_decision", fake_reasoner)
    monkeypatch.setattr(main_reasoner, "run_executor", lambda current: current)

    result = MainReasonerStrategy().run(state, thread_id="test")

    assert calls == ["reasoner", "reasoner"]
    assert result.reasoner_result is not None
    assert result.reasoner_result.result[0].content == "final answer"
    assert result.node_states.planner.plan_count == 2


@pytest.mark.parametrize("successful, max_turns", [(True, 1), (True, 20), (False, 20)])
def test_final_checkpoint_exits_main_tool_loop_and_only_generates_response(
    checkpoint_state_factory, main_state_factory, plan_factory, plan_step_factory, monkeypatch, successful, max_turns,
):
    state = checkpoint_state_factory(profile=TOP_LEVEL_PROFILE, profile_overrides={"max_turns": max_turns})
    calls = []

    def decide(active, **kwargs):
        calls.append(kwargs.get("tool_choice"))
        assert len(calls) <= 2, "Completion must not re-enter the tool-enabled reasoner"
        if len(calls) == 1:
            args = {"task_completed": True}
            if not successful:
                args["note"] = ""
            return DecisionResult(
                plan=plan_factory(steps=[plan_step_factory(tool="add_checkpoint", args=args)]),
                status=DecisionStatus.CONTINUE,
            )
        assert active.checkpoints.task_completed is successful
        return DecisionResult(
            plan=plan_factory(steps=[]), status=DecisionStatus.SATISFIED if successful else DecisionStatus.BLOCKED,
            raw_content="Task finished." if successful else "Checkpoint failed.",
        )

    monkeypatch.setattr(main_reasoner, "run_decision", decide)
    main_state = main_state_factory(execution_context=state.execution_context)
    main_state.main_agent_state = state
    run_main_request_strategy(main_state)
    completed = main_state.main_agent_state

    assert calls == [None, "none" if successful else None]
    assert len(completed.checkpoints.render().splitlines()) == (1 if successful else 0)
    assert completed.checkpoints.task_completed is successful
    assert completed.reasoner_result.result[0].content == ("Task finished." if successful else "Checkpoint failed.")
    assert completed.result.answer_status == (AnswerStatus.SUCCESS if successful else AnswerStatus.PARTIAL_SUCCESS)
    assert completed.result.execution_status == (ExecutionStatus.SUCCESS if successful else ExecutionStatus.PARTIAL)
    assert main_state.result.agent_result.answer_status == completed.result.answer_status
    assert main_state.result.agent_result.execution_status == completed.result.execution_status


def test_main_reasoner_does_not_force_a_tool_on_the_first_turn(
    plan_factory,
    agent_profile_factory,
    agent_state_factory,
    monkeypatch,
) -> None:
    state = agent_state_factory(
        profile=agent_profile_factory(name="request_orchestrator", scope="main_agent", max_turns=1),
        task="Who wrote The Three-Body Problem?",
        execution_context=AgentExecutionContext.new(),
        llm=object(),
    )
    captured = {}

    def fake_decision(*args, **kwargs):
        captured.update(kwargs)
        return DecisionResult(plan=plan_factory(steps=[]), status=DecisionStatus.SATISFIED, raw_content="{}")

    monkeypatch.setattr(main_reasoner, "run_decision", fake_decision)
    monkeypatch.setattr(main_reasoner, "run_executor", lambda current: current)

    MainReasonerStrategy().run(state, thread_id="test")

    assert captured.get("tool_choice") is None


def test_main_reasoner_does_not_receive_planner_only_tool_constraints(
    agent_profile_factory,
    agent_state_factory,
) -> None:
    state = agent_state_factory(
        profile=agent_profile_factory(name="request_orchestrator", scope="main_agent"),
        task="Research this topic",
        execution_context=AgentExecutionContext.new(),
        llm=object(),
    )

    prompt, _ = main_reasoner.build_reasoner_prompt(state)
    rendered = prompt.build()

    assert "Do not make one planned tool step depend on another step's output" not in rendered
    assert "Use at most ONE web search tool call in the entire plan" not in rendered
    assert "Tool calls may be planned across multiple reasoner turns" not in rendered
    assert "Ground factual claims, citations, URLs, and generated document content" in rendered


def test_main_reasoner_represents_agents_as_tool_shaped_capabilities(
    agent_profile_factory,
    agent_state_factory,
) -> None:
    from capabilities.registry.global_registry import register_default_tools

    register_default_tools()
    state = agent_state_factory(
        profile=agent_profile_factory(name="request_orchestrator", scope="main_agent"),
        task="Research this topic",
        execution_context=AgentExecutionContext.new(),
        llm=object(),
    )
    delegated = agent_state_factory(
        profile=agent_profile_factory(
            name="delegate",
            scope="main_agent",
            description="Research a topic using multiple sources.",
        ),
        execution_context=state.execution_context,
        llm=object(),
    )
    register_agent_tools([delegated.agent_profile], user_id=state.execution_context.user_profile.user_id)
    state.inputs.discovered_capabilities = CapabilityDiscoveryResult(
        agents=[AvailableAgent(agent="delegate", description=delegated.agent_profile.description)]
    )

    prompt, tools = main_reasoner.build_reasoner_prompt(state)

    assert all(isinstance(item, AvailableTool) for item in prompt.available_tools)
    capabilities = prompt.sections_raw["available_tools"]
    assert all(isinstance(item, dict) for item in capabilities)
    delegate_capability = next(item for item in capabilities if item["name"] == "delegate")
    assert delegate_capability["category"] == "agents"
    assert "agent" not in delegate_capability
    assert "delegate" in {tool.name for tool in tools}


def test_top_level_reasoner_exposes_math_guidance_on_the_tool_only() -> None:
    assert "math_calculate" in TOP_LEVEL_PROFILE.tool_names
    assert "arithmetic and percentages" in TOP_LEVEL_PROFILE.tools_by_name["math_calculate"].description
    assert "math_calculate" not in TOP_LEVEL_PROFILE.planner_instruction
    assert "coding agent" not in TOP_LEVEL_PROFILE.planner_instruction


def test_top_level_reasoner_does_not_receive_subagent_decision_contract(agent_state_factory) -> None:
    state = agent_state_factory(
        profile=TOP_LEVEL_PROFILE,
        task="Find the answer",
        execution_context=AgentExecutionContext.new(),
        llm=object(),
    )

    prompt, _ = main_reasoner.build_reasoner_prompt(state)

    assert "OUTPUT CONTRACT" not in prompt.build()


def test_top_level_reasoner_uses_profile_management_facade(agent_state_factory) -> None:
    state = agent_state_factory(
        profile=TOP_LEVEL_PROFILE,
        task="Remember that I prefer concise technical explanations.",
        execution_context=AgentExecutionContext.new(),
        llm=object(),
    )
    state.inputs.discovered_capabilities = CapabilityDiscoveryResult(
        tools=[AvailableTool(name="user_update_tone", description="Update tone")]
    )

    _, tools = main_reasoner.build_reasoner_prompt(state)

    assert "user_update_tone" not in {tool.name for tool in tools}
    assert "user_management" in {tool.name for tool in tools}


def test_top_level_reasoner_exposes_memory_detail_with_search_guidance(agent_state_factory) -> None:
    state = agent_state_factory(
        profile=TOP_LEVEL_PROFILE,
        task="What did we previously discuss about agent delegation?",
        execution_context=AgentExecutionContext.new(),
        llm=object(),
    )
    state.inputs.discovered_capabilities = CapabilityDiscoveryResult(
        tools=[
            AvailableTool(name="memory_search", description="Search memories"),
            AvailableTool(name="memory_detail", description="Read memory detail"),
        ]
    )

    _, tools = main_reasoner.build_reasoner_prompt(state)

    assert "memory_search" in {tool.name for tool in tools}
    assert "memory_detail" in {tool.name for tool in tools}


@pytest.mark.parametrize("task", [
    "Compare two agent frameworks.",
    "Create a CSV with sample sales records.",
    "Create a Python script.",
    "Generate a multiplication table.",
])
def test_main_reasoner_does_not_inject_tool_routing_checklists(agent_state_factory, task) -> None:
    state = agent_state_factory(profile=TOP_LEVEL_PROFILE, task=task)
    prompt, _ = main_reasoner.build_reasoner_prompt(state)
    for removed in (
        "For straightforward arithmetic", "CSV or other structured data-file generation",
        "Python scripts or other source-code artifacts", "prefer the research agent",
        "use 1 through 10", "safe, conventional, reversible default", "products Rules:",
        "For prior-conversation questions", "For generated files, do not invent",
    ):
        assert removed not in prompt.rules


def test_main_reasoner_appends_subagent_result_to_next_llm_message_history(
    plan_factory,
    plan_step_factory,
    agent_profile_factory,
    agent_state_factory,
) -> None:
    state = agent_state_factory(
        profile=agent_profile_factory(name="request_orchestrator", scope="main_agent"),
        execution_context=AgentExecutionContext.new(),
        llm=object(),
    )
    state.node_states.planner.plan = plan_factory(steps=[plan_step_factory(
        id="E1",
        plan="Create the document.",
        tool="document_writing",
        args={"task": "Create the document."},
    )])
    state.direct_tool_results.append(ToolResult(
        plan_step_id=state.node_states.planner.plan.steps[0].db_id,
        tool_name="document_writing",
        result={
            "agent": "document_writing",
            "status": "success",
            "summary": "File created.",
            "evidence": [],
        },
    ))

    append_execution_messages(state)

    assert len(state.reasoner_message_history) == 2
    assert state.reasoner_message_history[0].tool_calls[0]["name"] == "document_writing"
    assert state.reasoner_message_history[0].tool_calls[0]["args"] == {
        "parameters": {"task": "Create the document."},
        "hypothesis": "",
    }
    assert "File created." in state.reasoner_message_history[1].content


def test_runtime_discovery_tool_is_static_and_updates_active_capabilities(
    agent_profile_factory,
    main_state_factory,
    agent_state_factory,
    monkeypatch,
) -> None:
    main_state = main_state_factory(
        task="Find a meal",
        execution_context=AgentExecutionContext.new(),
        llm=object(),
        agent_profiles=[],
    )
    agent_state = agent_state_factory(
        profile=agent_profile_factory(name="request_orchestrator", scope="main_agent"),
        execution_context=main_state.execution_context,
        llm=object(),
    )
    expected = CapabilityDiscoveryResult(
        tools=[AvailableTool(name="food_search", description="Find food")],
        agents=[AvailableAgent(agent="meal_agent", description="Find meals")],
    )
    monkeypatch.setattr("capabilities.discovery.discover_capabilities_tool.capability_discovery", lambda *args, **kwargs: expected)
    with bind_agent_context(agent_state):
        output = CAPABILITY_DISCOVERY_TOOL.invoke({"prompt": "a recipe search tool"})

    assert CAPABILITY_DISCOVERY_TOOL.name == "discover_capabilities"
    assert output["tools"][0]["name"] == "food_search"
    assert agent_state.inputs.discovered_capabilities == expected


def test_user_management_static_tool_runs_profile_agent(
    plan_factory,
    plan_step_factory,
    agent_profile_factory,
    main_state_factory,
    agent_state_factory,
    monkeypatch,
) -> None:
    main_state = main_state_factory(
        task="Remember my preference",
        execution_context=AgentExecutionContext.new(),
        llm=object(),
        agent_profiles=[build_profile_management_profile()],
    )
    agent_state = agent_state_factory(
        profile=agent_profile_factory(name="request_orchestrator", scope="main_agent"),
        execution_context=main_state.execution_context,
        llm=object(),
    )
    captured: list[str] = []

    def fake_runner(profile_state):
        captured.append(profile_state.inputs.task)
        return profile_state

    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: fake_runner)
    from agent_runtime.execution.tool_executor import run_executor

    agent_state.agent_profile = TOP_LEVEL_PROFILE
    step = plan_step_factory(
        id="E1", tool="user_management", plan="Remember the preference.",
        args={"task": "Remember that I like spicy food."},
    )
    agent_state.node_states.planner.plan = plan_factory(steps=[step])
    run_executor(agent_state)
    output = agent_state.direct_tool_results[0]

    assert captured == ["Remember that I like spicy food."]
    assert output.tool_name == "user_management"
    assert set(output.result) == {"checkpoints", "relevant_evidence", "artifact_paths"}
    assert output.state.status == "needs_input"
    assert len(agent_state.substates) == 1


