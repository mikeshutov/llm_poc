import asyncio
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError
from temporalio.converter import DataConverter
from temporalio.testing import ActivityEnvironment

from agent_runtime.temporal.activities import agent_request as activities
from agent_runtime.temporal import client as temporal_client
from agent_runtime.temporal.constants import AGENT_REQUEST_WORKFLOW_ID_FORMAT
from agent_runtime.models.orchestrator_result import OrchestratorResult
from agent_runtime.temporal.models import AgentRequestInput, AgentRequestReference
from agent_runtime.temporal.workflows import agent_request as workflows
from personalization.profile.models import GeoMetadata


@pytest.mark.parametrize("value", [
    AgentRequestInput("conversation", "user", "Question"),
    AgentRequestInput("conversation", "user", "Question", context_limit=2, geometadata={
        "current_datetime": "2026-01-01T12:00:00-05:00", "current_weekday": "Thursday",
        "timezone": "America/Toronto", "location": {"city": "Toronto"},
    }),
    AgentRequestReference("conversation", "roundtrip", "execution"),
])
def test_request_payloads_roundtrip_through_temporal_converter(value):
    async def verify():
        converter = DataConverter.default
        payloads = await converter.encode([value])
        assert await converter.decode(payloads, [type(value)]) == [value]

    asyncio.run(verify())


def test_request_defaults():
    request = AgentRequestInput("conversation", "user", "Question")
    assert request.context_limit == 5
    assert request.geometadata is None


def test_execute_agent_request_uses_shared_temporal_client(monkeypatch):
    request = AgentRequestInput("conversation", "user", "Question")
    reference = AgentRequestReference("conversation", "roundtrip", "execution")
    client = MagicMock()
    client.execute_workflow = AsyncMock(return_value=reference)
    connect = AsyncMock(return_value=client)
    monkeypatch.setattr(temporal_client.TemporalClient, "connect", connect)

    result = asyncio.run(temporal_client.execute_agent_request(request))

    assert result is reference
    connect.assert_awaited_once_with()
    client.execute_workflow.assert_awaited_once()
    assert client.execute_workflow.call_args.args[1] == request
    workflow_id = client.execute_workflow.call_args.kwargs["workflow_id"]
    assert workflow_id.startswith("agent-request-user-conversation-")
    assert workflow_id == AGENT_REQUEST_WORKFLOW_ID_FORMAT.format(
        user_id="user",
        conversation_id="conversation",
        request_id=workflow_id.rsplit("-", 1)[-1],
    )


@pytest.mark.parametrize("geometadata", [None, {
    "current_datetime": "2026-01-01T12:00:00-05:00", "current_weekday": "Thursday",
    "timezone": "America/Toronto", "location": {"city": "Toronto"},
}])
def test_activity_forwards_request_and_returns_persisted_ids(
    conversation_roundtrip_factory, monkeypatch, geometadata,
):
    roundtrip = conversation_roundtrip_factory()
    service = MagicMock(return_value=(OrchestratorResult(answer=["answer"]), roundtrip))
    state_repository = MagicMock()
    state_repository.get_main_state_id.return_value = "execution-id"
    monkeypatch.setattr(activities, "run_request_orchestrator_for_query", service)
    monkeypatch.setattr(activities, "AgentStateRepository", lambda: state_repository)
    request = AgentRequestInput(str(roundtrip.conversation_id).upper(), "user", "Question", 2, geometadata)

    result = ActivityEnvironment().run(activities.run_agent_request, request)

    service.assert_called_once_with(
        conversation_id=request.conversation_id,
        user_query=request.query,
        user_id=request.user_id,
        context_limit=2,
        geometadata=GeoMetadata.model_validate(geometadata) if geometadata is not None else None,
    )
    assert result.conversation_id == str(roundtrip.conversation_id)
    assert result.roundtrip_id == str(roundtrip.id)
    assert result.execution_id == "execution-id"
    assert set(result.__dataclass_fields__) == {"conversation_id", "roundtrip_id", "execution_id", "result"}
    assert result.result.answer == ["answer"]
    state_repository.get_main_state_id.assert_called_once()


def test_activity_requires_persisted_agent_state(conversation_roundtrip_factory, monkeypatch):
    roundtrip = conversation_roundtrip_factory()
    monkeypatch.setattr(
        activities, "run_request_orchestrator_for_query", MagicMock(return_value=(object(), roundtrip)),
    )
    repository = MagicMock()
    repository.get_main_state_id.return_value = None
    monkeypatch.setattr(activities, "AgentStateRepository", lambda: repository)

    with pytest.raises(RuntimeError, match="Agent state was not persisted"):
        ActivityEnvironment().run(
            activities.run_agent_request,
            AgentRequestInput(str(roundtrip.conversation_id), "user", "Question"),
        )


def test_invalid_geometadata_does_not_execute_request(monkeypatch):
    service = MagicMock()
    monkeypatch.setattr(activities, "run_request_orchestrator_for_query", service)
    with pytest.raises(ValidationError):
        ActivityEnvironment().run(
            activities.run_agent_request,
            AgentRequestInput("conversation", "user", "Question", geometadata={}),
        )
    service.assert_not_called()


@pytest.mark.parametrize("error", [ValueError("Ownership mismatch"), RuntimeError("Provider failed")])
def test_activity_propagates_service_failure_without_retry(monkeypatch, error):
    service = MagicMock(side_effect=error)
    monkeypatch.setattr(activities, "run_request_orchestrator_for_query", service)
    with pytest.raises(type(error)) as raised:
        ActivityEnvironment().run(activities.run_agent_request, AgentRequestInput("conversation", "user", "Question"))
    assert raised.value is error
    service.assert_called_once()


def test_workflow_invokes_one_activity_with_safe_policy(monkeypatch):
    request = AgentRequestInput("conversation", "user", "Question")
    reference = AgentRequestReference("conversation", "roundtrip", "execution")
    execute = AsyncMock(return_value=reference)
    monkeypatch.setattr(workflows.workflow, "execute_activity", execute)

    assert asyncio.run(workflows.AgentRequestWorkflow().run(request)) is reference

    execute.assert_awaited_once()
    assert execute.call_args.args == ("run_agent_request", request)
    assert execute.call_args.kwargs["result_type"] is AgentRequestReference
    assert execute.call_args.kwargs["start_to_close_timeout"] == timedelta(minutes=30)
    assert execute.call_args.kwargs["retry_policy"].maximum_attempts == 1


def test_workflow_propagates_activity_failure(monkeypatch):
    error = RuntimeError("Activity failed")
    execute = AsyncMock(side_effect=error)
    monkeypatch.setattr(workflows.workflow, "execute_activity", execute)
    with pytest.raises(RuntimeError) as raised:
        asyncio.run(workflows.AgentRequestWorkflow().run(AgentRequestInput("conversation", "user", "Question")))
    assert raised.value is error
    execute.assert_awaited_once()


def test_workflow_import_does_not_initialize_runtime_or_providers(tmp_path):
    script = """
import sys
from agent_runtime.temporal.workflows.agent_request import AgentRequestWorkflow
for name in (
    'agent_runtime.service', 'agent_runtime.orchestrator',
    'agent_runtime.temporal.activities.agent_request',
    'agent_runtime.models.agent_state', 'agent_runtime.models.main_state',
    'llm.clients.llm_client', 'llm.clients.embeddings', 'openai', 'anthropic',
):
    assert name not in sys.modules, name
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
