from uuid import uuid4

import pytest

from capabilities.registry import global_registry
from common.signatures import build_signature
from capabilities.registry.repository.message_repository import MessageToolRepository


@pytest.fixture
def message_tool_repository_factory(recording_conversation_repository_factory):
    def create(*, repository=None):
        return MessageToolRepository(
            repository=recording_conversation_repository_factory() if repository is None else repository,
        )

    return create


@pytest.fixture(autouse=True)
def registered_tool_registry(monkeypatch):
    """Keep the registry object stable while isolating each test's registrations."""
    registry = global_registry.GLOBAL_TOOL_REGISTRY
    monkeypatch.setattr(registry, "_tools", {})
    monkeypatch.setattr(registry, "_rate_limit_states", global_registry.ToolRegistry()._rate_limit_states)
    monkeypatch.setattr(global_registry, "_REGISTERED_DEFAULTS", False)
    global_registry.register_default_tools()
    return registry


class RecordingToolRepository:
    def __init__(self, *, records=None):
        self.records = dict(records or {})
        self.visible_evidence = {}

    def count_request_hash(self, roundtrip_id, signature):
        return sum(
            record["roundtrip_id"] == roundtrip_id
            and build_signature({"tool_name": record["step"].tool, "input": record["input_payload"]}) == signature
            for record in self.records.values()
        )

    def append_tool_call(self, roundtrip_id, plan, step, **kwargs):
        call_id = uuid4()
        self.records[call_id] = {"roundtrip_id": roundtrip_id, "plan": plan, "step": step, **kwargs}
        return call_id

    def get_tool_results(self, ids):
        return [
            self.records[call_id]["output_payload"].model_copy(update={"tool_call_id": call_id})
            for call_id in ids
        ]

    def set_visible_evidence(self, ids, evidence_ids):
        for identifier in ids:
            self.visible_evidence.setdefault(identifier, list(evidence_ids))
            output = self.records[identifier]["output_payload"]
            self.records[identifier]["output_payload"] = output.model_copy(update={
                "visible_evidence_ids": self.visible_evidence[identifier],
            })


@pytest.fixture
def tool_repository_factory(monkeypatch):
    def create(*, records=None):
        repository = RecordingToolRepository(records=records)
        monkeypatch.setattr("agent_runtime.execution.tool_executor.MessageToolRepository", lambda: repository)
        monkeypatch.setattr("agent_runtime.models.agent_state.message_repository.MessageToolRepository", lambda: repository)
        return repository

    return create


@pytest.fixture
def recording_tool_repository(tool_repository_factory):
    return tool_repository_factory()
