from copy import deepcopy
from dataclasses import dataclass
from unittest.mock import Mock
from uuid import uuid4

import pytest
import agent_runtime.service as request_service
from agent_runtime.models.agent_inputs import AgentInputs
from agent_runtime.models.agent_result import AgentResult
from agent_runtime.models.agent_state import AgentState
from agent_runtime.models.orchestrator_result import OrchestratorResult
from llm.conversation_model_config import ConversationModelConfig
from personalization.profile.models import UserProfile
from common.config import ANONYMOUS_OWNER

from conversation.models.conversation_models import (
    Conversation, ConversationMessage, ConversationRoundtrip, ConversationSummary,
    ConversationRoundtripStatus, ConversationContext,
)
from conversation.repository.conversation_repository import ConversationRepository
from conversation.repository.message_repository import MessageRepository


class RecordingConversationRepository:
    def __init__(self, *, llm_calls=(), conversation_events=(), messages=()) -> None:
        self.llm_calls = list(llm_calls)
        self.conversation_events = list(conversation_events)
        self.messages = list(messages)

    def record_llm_usage(self, **kwargs):
        self.llm_calls.append(kwargs)
        return kwargs

    def append_node_log(self, scope_type, scope_id, **kwargs):
        payload = kwargs.get("payload") or {}
        node_name = kwargs.get("node_name") or payload.get("agent_name") or payload.get("source", "")
        self.conversation_events.append({
            "scope_type": scope_type,
            "scope_id": scope_id,
            "roundtrip_id": scope_id if scope_type == "roundtrip" else None,
            "event_type": kwargs.get("event_type"),
            "source": node_name,
            "agent_name": node_name,
            "node_name": node_name,
            "payload": payload,
        })
        return type("RecordedLog", (), {"id": uuid4()})()

    def create_message(self, roundtrip_id, **kwargs):
        message = {"roundtrip_id": roundtrip_id, **kwargs}
        self.messages.append(message)
        payload = kwargs.get("payload") or {}
        if payload.get("kind"):
            self.conversation_events.append({
                "roundtrip_id": roundtrip_id,
                "event_type": payload["kind"],
                "source": payload.get("source", ""),
                "agent_name": payload.get("agent_name", ""),
                "node_name": payload.get("node_name", ""),
                "iteration": payload.get("iteration"),
                "payload": payload,
            })
        return type("RecordedMessage", (), {"id": uuid4()})()

    def create_roundtrip_prompt(self, *args, **kwargs):
        return None


@pytest.fixture
def recording_conversation_repository_factory():
    return RecordingConversationRepository


@pytest.fixture
def conversation_message_factory():
    def create(**overrides):
        return ConversationMessage(**deepcopy({
            "id": uuid4(), "roundtrip_id": uuid4(), "conversation_id": uuid4(), "message_index": 0, "sequence": 0,
            "kind": "user", "visibility": "visible", "role": "user",
            "content": "", "payload": {}, "metadata": {},
            "parent_message_id": None, "created_at": "", **overrides,
        }))

    return create


@pytest.fixture
def conversation_tool_exchange_factory(conversation_message_factory):
    def create(*, tool="web_search", roundtrip_id=None, sequence=0, args=None, visible_evidence_ids=None,
               is_subagent=False, subagent_name=None, call_overrides=None, result_overrides=None):
        common = {
            "roundtrip_id": uuid4() if roundtrip_id is None else roundtrip_id,
            "visibility": "internal",
            "is_subagent": is_subagent, "subagent_name": subagent_name,
        }
        call = conversation_message_factory(**{
            **common, "kind": "tool_call", "role": "assistant", "sequence": sequence,
            "payload": {"tool_name": tool, "input_payload": deepcopy(args or {})},
            **deepcopy(call_overrides or {}),
        })
        result = conversation_message_factory(**{
            **common, "roundtrip_id": call.roundtrip_id,
            "kind": "tool_result", "role": "tool", "sequence": call.sequence + 1,
            "payload": {"tool_name": tool}, "parent_message_id": call.id,
            "visible_evidence_ids": deepcopy(visible_evidence_ids),
            **deepcopy(result_overrides or {}),
        })
        return call, result

    return create


@pytest.fixture
def conversation_roundtrip_factory():
    def create(**overrides):
        return ConversationRoundtrip(**deepcopy({
            "id": uuid4(), "conversation_id": uuid4(), "message_index": 1,
            "roundtrip_summary": "", "roundtrip_summary_embedding": None,
            "created_at": "2026-01-01", "metadata": {}, "status": ConversationRoundtripStatus.COMPLETED, **overrides,
        }))

    return create


@pytest.fixture
def conversation_repository_factory(database_connection_factory):
    """Build a real repository around a mocked DB connection, without opening one."""
    def create(*, rows=(), row=None):
        connection, cursor = database_connection_factory(rows=rows, row=row)
        repository = object.__new__(ConversationRepository)
        repository._conn = connection
        message_repository = object.__new__(MessageRepository)
        message_repository._conn = connection
        repository._message_repo = message_repository
        return repository, cursor

    return create


@pytest.fixture
def message_repository_factory(database_connection_factory):
    def create(*, rows=(), row=None):
        connection, cursor = database_connection_factory(rows=rows, row=row)
        repository = object.__new__(MessageRepository)
        repository._conn = connection
        return repository, cursor

    return create


class ContextConversationRepository:
    def __init__(self, *, roundtrips, messages):
        self.roundtrips = list(roundtrips)
        self.roundtrip = self.roundtrips[0]
        self.messages = list(messages)
        self.message_queries = []

    def get_conversation(self, conversation_id):
        return Conversation(conversation_id, "user-1", "Test", "", {}, {}, "", None)

    def get_latest_summary(self, conversation_id):
        return ConversationSummary(uuid4(), conversation_id, "", 0, "")

    def list_roundtrips(self, *args, **kwargs):
        return list(self.roundtrips)

    def list_messages(self, roundtrip_id=None, *, conversation_id=None, include_internal=True, exclude_subagents=False):
        self.message_queries.append((roundtrip_id or conversation_id, exclude_subagents))
        roundtrip_ids = [roundtrip_id] if roundtrip_id is not None else [
            roundtrip.id for roundtrip in self.roundtrips if roundtrip.conversation_id == conversation_id
        ]
        return [
            message for message in self.messages
            if message.roundtrip_id in roundtrip_ids
            and (include_internal or message.visibility == "visible")
            and (not exclude_subagents or not message.is_subagent)
        ]


@pytest.fixture
def context_repository_factory(conversation_roundtrip_factory, conversation_message_factory):
    def create(*, roundtrips=None, messages=None):
        roundtrips = [conversation_roundtrip_factory(roundtrip_summary="summary")] if roundtrips is None else roundtrips
        roundtrip = roundtrips[0]
        if messages is None:
            messages = [
                conversation_message_factory(roundtrip_id=roundtrip.id, content="Find boots."),
                conversation_message_factory(
                    roundtrip_id=roundtrip.id, sequence=1, kind="assistant", role="assistant",
                    content="Here are boots.", payload={"next_question": "What size?"},
                    metadata={"stage": "synthesis"},
                ),
            ]
        return ContextConversationRepository(roundtrips=roundtrips, messages=messages)

    return create


class RequestConversationRepository:
    def __init__(self):
        self.pending_calls: list[dict] = []
        self.update_calls: list[dict] = []
        self.conversation_id = uuid4()
        self.roundtrip_id = uuid4()

    def get_triggering_message_index(self, roundtrip_id):
        assert roundtrip_id == self.roundtrip_id
        return 0

    def get_conversation(self, conversation_id):
        assert conversation_id == self.conversation_id
        return Conversation(
            id=self.conversation_id,
            user_id='anonymous',
            title='Test Conversation',
            created_at='2026-08-08T00:00:00Z',
            metadata={},
            tone_state={},
            summary='',
            summary_embedding=None,
        )

    def create_pending_roundtrip(self, conversation_id, user_prompt, model_provider=None, model=None, roundtrip_summary=None, roundtrip_summary_embedding=None, metadata=None):
        self.pending_calls.append(
            {
                'conversation_id': conversation_id,
                'user_prompt': user_prompt,
                'model': model,
                'model_provider': model_provider,
                'metadata': metadata,
            }
        )
        return ConversationRoundtrip(
            id=self.roundtrip_id,
            conversation_id=conversation_id,
            message_index=0,
            roundtrip_summary=None,
            roundtrip_summary_embedding=None,
            created_at='2026-08-08T00:00:00Z',
            metadata=metadata or {},
            model_provider=model_provider,
            model=model,
            status=ConversationRoundtripStatus.PENDING,
        )

    def update_roundtrip(self, roundtrip_id, response, payload, roundtrip_summary=None, roundtrip_summary_embedding=None, metadata=None, status=ConversationRoundtripStatus.COMPLETED):
        self.update_calls.append(
            {
                'roundtrip_id': roundtrip_id,
                'response': response,
                'payload': payload,
                'roundtrip_summary': roundtrip_summary,
            }
        )
        return ConversationRoundtrip(
            id=roundtrip_id,
            conversation_id=self.conversation_id,
            message_index=0,
            roundtrip_summary=roundtrip_summary,
            roundtrip_summary_embedding=roundtrip_summary_embedding,
            created_at='2026-08-08T00:00:00Z',
            metadata={**(self.pending_calls[0]['metadata'] or {}), **(metadata or {})},
            model_provider=self.pending_calls[0]['model_provider'],
            model=self.pending_calls[0]['model'],
            status=status,
        )


class ConversationModelConfigRepositoryStub:
    def __init__(self, config, conversation_id):
        self.config = config
        self.conversation_id = conversation_id

    def resolve(self, conversation_id):
        assert conversation_id == self.conversation_id
        return self.config

@pytest.fixture
def request_conversation_repository_factory():
    return RequestConversationRepository


@pytest.fixture
def conversation_model_config_repository_factory():
    return ConversationModelConfigRepositoryStub


@dataclass
class RequestServiceHarness:
    repository: RequestConversationRepository
    state: AgentState
    model_config: ConversationModelConfig
    build_context: Mock
    build_profile: Mock
    run_agent: Mock
    saves: list[dict]


@pytest.fixture
def request_service_factory(
    monkeypatch, request_conversation_repository_factory, conversation_model_config_repository_factory,
    execution_state_factory, record_agent_saves,
):
    """Isolate request orchestration while retaining its real context/cursor/save wiring."""
    def create(*, config=None, context=None, user_profile=None, result=None, message_cursor=0):
        repository = request_conversation_repository_factory()
        state = execution_state_factory()
        config = ConversationModelConfig.build_default() if config is None else config
        build_context = Mock(return_value=ConversationContext() if context is None else context)
        build_profile = Mock(return_value=(
            UserProfile(user_id=ANONYMOUS_OWNER) if user_profile is None else user_profile
        ))
        result = OrchestratorResult(agent_result=AgentResult(), answer=["done"]) if result is None else result
        run_agent = Mock(return_value=result)

        def initialize(main_state):
            state.inputs = AgentInputs.new(task=main_state.task, request_task=main_state.task)
            state.execution_context = main_state.execution_context
            main_state.main_agent_state = state
            return state

        monkeypatch.setattr(repository, "get_triggering_message_index", Mock(return_value=message_cursor))
        monkeypatch.setattr(request_service, "get_conversation_repo", lambda: repository)
        model_repository = conversation_model_config_repository_factory(config, repository.conversation_id)
        monkeypatch.setattr(request_service, "get_conversation_model_config_repo", lambda: model_repository)
        monkeypatch.setattr(request_service, "build_roundtrip_context", build_context)
        monkeypatch.setattr(request_service, "build_user_profile", build_profile)
        monkeypatch.setattr(request_service, "initialize_request_agent_state", initialize)
        monkeypatch.setattr(request_service, "run_agent", run_agent)
        monkeypatch.setattr(request_service, "embed_text", Mock(return_value=[0.1, 0.2, 0.3]))
        return RequestServiceHarness(
            repository=repository, state=state, model_config=config,
            build_context=build_context, build_profile=build_profile,
            run_agent=run_agent, saves=record_agent_saves(),
        )
    return create
