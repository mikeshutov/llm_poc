from agent_runtime.context import bind_agent_context
from agent_runtime.execution.tool_executor import _agent_completion_result
from agent_runtime.models.agent_checkpoint import AgentToolResult
from agent_runtime.models.agent_result import AnswerStatus, ExecutionStatus
from capabilities.adapters.workspace.checkpoint import add_checkpoint
from capabilities.registry.constants import TOOL_NAME_WORKSPACE_FILE_PROMOTE
from retrieval.evidence import ToolResult
from tests.fixtures.evidence import selected_evidence


def test_handoff_tracks_file_ids_and_child_ids_without_copying_sources(checkpoint_state_factory, evidence_factory):
    state = checkpoint_state_factory()
    state.direct_tool_results = [ToolResult(tool_name="web_search", evidence=[
        evidence_factory(id="source-1"), evidence_factory(id="source-2"),
    ])]
    with bind_agent_context(state):
        add_checkpoint.invoke({"relevant_evidence": selected_evidence("source-1", "source-2")})
        add_checkpoint.invoke({"relevant_evidence": selected_evidence("source-1")})
    state.direct_tool_results = [ToolResult(tool_name="delegate", result=AgentToolResult(
        checkpoints="", relevant_evidence=selected_evidence("child-source", "source-1", "discarded-child-source"),
    ).model_dump())]
    with bind_agent_context(state):
        add_checkpoint.invoke({"relevant_evidence": selected_evidence("child-source")})
    result = _agent_completion_result(agent_name="research", state=state)
    assert {item["id"] for item in result.result["relevant_evidence"]} == {"source-1", "source-2", "child-source"}
    assert result.result["checkpoints"] == state.checkpoints.render()
    assert "checkpoint_path" not in result.result
    assert result.evidence == []
    assert "discarded-child-source" not in {item["id"] for item in result.result["relevant_evidence"]}


def test_agent_tool_result_has_only_checkpoint_handoff_fields():
    result = AgentToolResult(checkpoints="", relevant_evidence=selected_evidence())
    assert result.model_dump() == {
        "checkpoints": "", "relevant_evidence": selected_evidence(), "artifact_paths": [],
    }


def test_handoff_preserves_latest_finding_for_each_selected_record(checkpoint_state_factory, evidence_factory):
    state = checkpoint_state_factory()
    state.direct_tool_results = [ToolResult(evidence=[evidence_factory(id="silver-deficit")])]
    with bind_agent_context(state):
        add_checkpoint.invoke({"relevant_evidence": selected_evidence("silver-deficit", relevance="Initial estimate")})
        add_checkpoint.invoke({"relevant_evidence": selected_evidence("silver-deficit", relevance="Silver 2024 deficit: 148.9 Moz")})
    result = _agent_completion_result(agent_name="delegate", state=state)
    assert result.result["relevant_evidence"] == selected_evidence("silver-deficit", relevance="Silver 2024 deficit: 148.9 Moz")
    assert "Initial estimate" not in result.result["checkpoints"]
    assert state.checkpoints.entries[0].relevant_evidence[0].relevance == "Initial estimate"
    assert "Silver 2024 deficit: 148.9 Moz" in result.result["checkpoints"]
    assert "relevant_evidence_ids" not in result.result


def test_handoff_returns_only_successfully_promoted_artifacts(checkpoint_state_factory, evidence_factory):
    state = checkpoint_state_factory()
    promoted = evidence_factory(type="file", source=TOOL_NAME_WORKSPACE_FILE_PROMOTE,
                                metadata={"storage_path": "artifacts/report.md"})
    second = evidence_factory(type="file", source=TOOL_NAME_WORKSPACE_FILE_PROMOTE,
                              metadata={"storage_path": "artifacts/chart.svg"})
    draft = evidence_factory(type="file", source="workspace_file_write",
                             metadata={"storage_path": "workspace/draft.md"})
    failed = evidence_factory(type="file", source=TOOL_NAME_WORKSPACE_FILE_PROMOTE,
                              metadata={"storage_path": "artifacts/failed.md"})
    state.direct_tool_results = [
        ToolResult(tool_name=TOOL_NAME_WORKSPACE_FILE_PROMOTE, evidence=[promoted, promoted]),
        ToolResult(tool_name="artifact_wrapper", evidence=[second]),
        ToolResult(tool_name="workspace_file_write", evidence=[draft]),
        ToolResult(tool_name=TOOL_NAME_WORKSPACE_FILE_PROMOTE, evidence=[failed], result={"error": "Promotion failed"}),
    ]
    state.result = state.result.copy(answer_status=AnswerStatus.SUCCESS, execution_status=ExecutionStatus.SUCCESS)

    result = _agent_completion_result(agent_name="writer", state=state)

    assert result.state.status == "completed"
    assert result.evidence == [promoted, second]
    assert result.result["artifact_paths"] == ["artifacts/report.md", "artifacts/chart.svg"]
    assert result.result["relevant_evidence"] == []
    assert state.direct_tool_results[2].evidence == [draft]
