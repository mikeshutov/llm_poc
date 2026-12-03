from unittest.mock import Mock
from uuid import uuid4

from agent_runtime.planning.prompts.planner_prompt import build_planner_prompt
from agent_runtime.evidence_refs import project_evidence_refs
from agent_runtime.execution.tool_executor import _agent_completion_result, run_executor
from agents.research.profile import RESEARCH_PROFILE
from capabilities.registry.constants import (
    TOOL_CATEGORY_BOOKS,
    TOOL_CATEGORY_FILE_MANAGEMENT,
    TOOL_CATEGORY_KNOWLEDGE,
    TOOL_CATEGORY_LANGUAGE,
    TOOL_CATEGORY_WEB_SEARCH,
)
from agents.research.prompts import build_research_rules
from retrieval.evidence import ToolResult
from tests.fixtures.evidence import selected_evidence


def test_research_agent_records_a_structured_checkpoint_handoff() -> None:
    assert RESEARCH_PROFILE.name == "research"
    assert RESEARCH_PROFILE.allowed_categories == {
        TOOL_CATEGORY_WEB_SEARCH,
        TOOL_CATEGORY_KNOWLEDGE,
        TOOL_CATEGORY_BOOKS,
        TOOL_CATEGORY_LANGUAGE,
    }
    assert not {TOOL_CATEGORY_FILE_MANAGEMENT, "profile"}.intersection(RESEARCH_PROFILE.allowed_category_names())
    assert {tool.name for tool in RESEARCH_PROFILE.static_tools} >= {
        "add_checkpoint",
        "memory_lookup_evidence",
        "workspace_file_write",
        "workspace_file_read",
        "workspace_file_edit",
        "workspace_file_list",
        "workspace_file_promote",
    }
    assert not {"file_create", "file_delete", "workspace_file_delete", "writing_templates"}.intersection(
        RESEARCH_PROFILE.tool_names
    )


def test_research_agent_is_planner_executor_evaluator() -> None:
    assert RESEARCH_PROFILE.execution_strategy.value == "planner_executor_evaluator"
    assert RESEARCH_PROFILE.max_turns == 20
    assert RESEARCH_PROFILE.can_delegate_agents
    assert RESEARCH_PROFILE.default_available_agent_names == {"delegate"}
    assert RESEARCH_PROFILE.uses_checkpoints


def test_research_rules_use_web_search_query_text_argument() -> None:
    rules = build_research_rules()

    assert "query_text" in rules
    assert "not `query`" in rules
    assert "checkpoint notes" in rules
    assert "research-{topic}.md" not in rules
    assert "document-writing agent" in rules


def test_research_uses_strategy_memory_instructions() -> None:
    template = RESEARCH_PROFILE.planner_instruction
    normalized_template = " ".join(template.split())

    assert "{checkpoint_path}" not in template
    assert "At the start of every reasoning cycle" not in template
    assert "add_checkpoint" in normalized_template
    assert "source_tool_call_ids" not in normalized_template
    assert "discard_tool_call_ids" not in normalized_template
    assert "must not be passed in `source_tool_call_ids`" not in normalized_template
    assert "Pass the evidence IDs summarized" not in template


def test_research_delegation_guidance_is_optional_and_profile_driven(agent_state_factory) -> None:
    state = agent_state_factory(profile=RESEARCH_PROFILE, task="Research a topic")
    state.available_agent_states = {}

    prompt, _ = build_planner_prompt(state)

    assert prompt.instruction == RESEARCH_PROFILE.planner_instruction
    assert "Delegate independent research questions when useful." in prompt.instruction
    assert "avoid duplicating completed work" in prompt.instruction
    assert "parallel" not in prompt.instruction


def test_research_brief_distills_selected_evidence_before_completion(agent_state_factory):
    state = agent_state_factory(profile=RESEARCH_PROFILE)
    prompt, tools = build_planner_prompt(state)
    assert "distills all evidence selected as relevant in your checkpoints" in prompt.instruction
    assert "omit discarded results and raw tool output" in prompt.instruction
    assert "source links for durable citations" in prompt.instruction
    assert "Read the file back" in prompt.instruction
    assert "promote it with workspace_file_promote" in prompt.instruction
    assert "Record the brief filename in a checkpoint before completing" in prompt.instruction
    assert "Do not create, write, validate, or promote" not in prompt.instruction
    assert {"memory_lookup_evidence", "workspace_file_write", "workspace_file_read", "workspace_file_promote"} <= {
        tool.name for tool in tools
    }


def test_research_can_write_validate_and_handoff_a_distilled_brief(
    checkpoint_state_factory, runtime_workspace, evidence_factory, file_asset_factory,
    plan_factory, plan_step_factory, monkeypatch,
):
    state = checkpoint_state_factory(profile=RESEARCH_PROFILE, user_id="user-123")
    selected_id, discarded_id = str(uuid4()), str(uuid4())
    state.direct_tool_results = [ToolResult(tool_name="web_search", evidence=[
        evidence_factory(id=selected_id, summary="Verified finding."),
        evidence_factory(id=discarded_id, summary="Unrelated finding."),
    ])]
    project_evidence_refs({"evidence_ids": [selected_id, discarded_id]}, state.evidence_refs)
    repository = Mock()
    repository.list_files.return_value = []
    repository.create_file.side_effect = lambda **kwargs: file_asset_factory(
        name=kwargs["name"], storage_path=kwargs["storage_path"], mime_type=kwargs["mime_type"],
        size_bytes=kwargs["size_bytes"],
    )
    monkeypatch.setattr("capabilities.adapters.workspace.files.AssetRepository", lambda: repository)
    monkeypatch.setattr("capabilities.adapters.workspace.files.scoped_file_path", lambda name, **kwargs: runtime_workspace / "managed" / name)
    monkeypatch.setattr("capabilities.adapters.workspace.files.static_file_url", lambda path: "/api/files/user-123/artifacts/research-brief.md")
    brief = "# Research brief\n\nVerified finding. [Primary source](https://example.com/source).\n\n## Gaps\nPublication date unconfirmed.\n"
    steps = [
        ("add_checkpoint", {"relevant_evidence": selected_evidence("ev_1"), "note": "Verified the useful finding."}),
        ("workspace_file_write", {"file_name": "research-brief.md", "content": brief}),
        ("workspace_file_read", {"file_name": "research-brief.md"}),
        ("workspace_file_promote", {"file_names": ["research-brief.md"]}),
        ("add_checkpoint", {"note": "Distilled brief validated and promoted: research-brief.md", "task_completed": True}),
    ]
    for tool, args in steps:
        state.begin_plan(plan_factory(steps=[plan_step_factory(tool=tool, args=args)]))
        run_executor(state)
        assert state.gather_tool_results()[-1].status == "completed"

    assert (runtime_workspace / "research-brief.md").read_text(encoding="utf-8") == brief
    assert (runtime_workspace / "managed" / "research-brief.md").read_text(encoding="utf-8") == brief
    assert state.checkpoints.task_completed
    handoff = _agent_completion_result(agent_name="research", state=state)
    assert handoff.result["relevant_evidence"] == selected_evidence(selected_id)
    assert handoff.result["artifact_paths"] == [(runtime_workspace / "managed" / "research-brief.md").as_posix()]
    assert handoff.evidence[0].data["title"] == "research-brief.md"
