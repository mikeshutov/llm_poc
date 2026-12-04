from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from conversation.models.conversation_models import ConversationContext
from personalization.profile.models import UserProfile
from agents.main.request import TOP_LEVEL_PROFILE
from agents.profile_management.profile import build_profile_management_profile
from agent_runtime.models.agent_execution_context import AgentExecutionContext
from retrieval.evidence import EvidenceView, ToolResult


@pytest.mark.parametrize("field_name,method_name", [
    ("relevant_evidence_ids", "gather_relevant_evidence_ids"),
    ("tool_call_ids", "gather_tool_call_ids"),
])
def test_main_state_aggregates_only_the_main_result(
    main_state_factory, execution_state_factory, field_name, method_name,
):
    main = main_state_factory()
    assert getattr(main, method_name)() == []
    root = execution_state_factory()
    child = execution_state_factory(parent=root)
    first, second = uuid4(), uuid4()
    root.result = root.result.copy(**{field_name: [first, second, first]})
    child.result = child.result.copy(**{field_name: [uuid4()]})
    main.main_agent_state = root

    assert getattr(main, method_name)() == [first, second]
    assert getattr(root.result, field_name) == [first, second, first]


def test_main_state_gathers_executed_results_without_rebasing_ids(
    main_state_factory, execution_state_factory, evidence_factory,
) -> None:
    main = main_state_factory(agent_profiles=[TOP_LEVEL_PROFILE])
    assert main.gather_tool_results() == []
    root = execution_state_factory(profile=TOP_LEVEL_PROFILE)
    child = execution_state_factory(parent=root, profile=build_profile_management_profile())
    main.main_agent_state = root
    evidence = evidence_factory()
    selected_id = UUID(evidence.id)
    child.direct_tool_results = [ToolResult(evidence=[evidence])]
    handoff = ToolResult(
        tool_call_id=uuid4(), plan_step_id=uuid4(), tool_name="user_management",
        result={"relevant_evidence": [{"evidence_id": evidence.id, "relevance": "Verified preference"}]},
    )
    main_result = ToolResult(
        tool_call_id=uuid4(), plan_step_id=uuid4(), tool_name="generic_web_search",
        evidence=[evidence],
    )
    root.direct_tool_results = [handoff, main_result]
    root.result = root.result.copy(relevant_evidence_ids=[selected_id])

    assert main.gather_tool_results() == [handoff, main_result]
    assert main.gather_relevant_evidence_ids() == [selected_id]
    assert main.gather_tool_results()[1].evidence[0].id == evidence.id


def test_main_state_gathers_top_level_main_agent_results(main_state_factory, agent_state_factory) -> None:
    user_profile = UserProfile()
    main_state = main_state_factory(
        task="Use main-agent evidence.",
        execution_context=AgentExecutionContext.new(
            conversation_context=ConversationContext(),
            user_profile=user_profile,
        ),
        llm=object(),
        agent_profiles=[TOP_LEVEL_PROFILE],
    )
    evidence_id = uuid4()
    top_level_state = agent_state_factory(
        profile=TOP_LEVEL_PROFILE,
        task=main_state.task,
        execution_context=main_state.execution_context,
        llm=object(),
    )
    top_level_state.direct_tool_results = [
        ToolResult(
            tool_name="generic_web_search",
            evidence=[EvidenceView(id=evidence_id, summary="Relevant",
        data={
            "title": "Selected result",
        })],
        )
    ]
    top_level_state.result = top_level_state.result.copy(relevant_evidence_ids=[evidence_id])
    main_state.main_agent_state = top_level_state

    assert main_state.gather_tool_results() == top_level_state.direct_tool_results
    assert main_state.gather_relevant_evidence_ids() == [evidence_id]


