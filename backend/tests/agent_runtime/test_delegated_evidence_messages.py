import json
from uuid import UUID

from langchain_core.messages import AIMessage, ToolMessage

from agent_runtime.execution import message_history
from agent_runtime.models.agent_state import AgentState
from capabilities.registry.constants import TOOL_NAME_LOOKUP_EVIDENCE
from retrieval.evidence import EvidenceView, ToolResult


def test_append_evidence_retrieval_message_adds_tool_exchange_and_result(monkeypatch, agent_state_factory):
    state = agent_state_factory()
    evidence = EvidenceView(id="evidence-1", summary="A retained finding")
    lookup_result = ToolResult(result={"evidence": [evidence]}, evidence=[evidence])

    class LookupTool:
        @staticmethod
        def invoke(args):
            assert args == {"evidence_ids": ["evidence-1"]}
            return lookup_result

    monkeypatch.setattr(message_history, "lookup_evidence", LookupTool())

    message_history.append_evidence_retrieval_message(state, ["evidence-1", "evidence-1"])

    assert len(state.direct_tool_results) == 1
    assert state.direct_tool_results[0].tool_name == TOOL_NAME_LOOKUP_EVIDENCE
    assert state.direct_tool_results[0].evidence[0].id == "evidence-1"
    assert isinstance(state.reasoner_message_history[0], AIMessage)
    assert state.reasoner_message_history[0].tool_calls[0]["name"] == TOOL_NAME_LOOKUP_EVIDENCE
    assert isinstance(state.reasoner_message_history[1], ToolMessage)
    assert state.reasoner_message_history[1].name == TOOL_NAME_LOOKUP_EVIDENCE
    assert json.loads(state.reasoner_message_history[1].content)["evidence"][0]["id"] == "evidence-1"
    UUID(state.reasoner_message_history[1].tool_call_id)


def test_append_evidence_retrieval_message_ignores_empty_ids(agent_state_factory, monkeypatch):
    state = agent_state_factory()

    class LookupTool:
        @staticmethod
        def invoke(_args):
            raise AssertionError("lookup should not be called")

    monkeypatch.setattr(message_history, "lookup_evidence", LookupTool())

    message_history.append_evidence_retrieval_message(state, ["", "  "])

    assert state.direct_tool_results == []
    assert state.reasoner_message_history == []


def test_append_evidence_retrieval_message_ignores_empty_lookup_results(monkeypatch, agent_state_factory):
    state = agent_state_factory()

    class LookupTool:
        @staticmethod
        def invoke(_args):
            return ToolResult(result={"evidence": []}, evidence=[])

    monkeypatch.setattr(message_history, "lookup_evidence", LookupTool())

    message_history.append_evidence_retrieval_message(state, ["missing-evidence"])

    assert state.direct_tool_results == []
    assert state.reasoner_message_history == []
