import pytest

from retrieval.evidence import ToolOutcome, ToolOutcomeStatus, ToolResult


@pytest.mark.parametrize("payload, outcome, status", [
    ({"task_completed": True}, None, "completed"),
    ({"status": "failed", "task_completed": True}, None, "error"),
    ({"error": "write failed", "task_completed": True}, None, "error"),
    ({"error_message": "write failed", "task_completed": True}, None, "error"),
    ({"status": "rejected", "task_completed": True}, None, "rejected"),
    ({"status": "duplicate", "task_completed": True}, None, "rejected"),
    ({"task_completed": True}, ToolOutcome(status=ToolOutcomeStatus.FAILED), "error"),
])
def test_tool_errors_take_precedence_over_completion_payloads(payload, outcome, status):
    result = ToolResult(tool_name="test_tool", result=payload, state=outcome)
    assert result.status == status
