from types import SimpleNamespace
from uuid import uuid4

import importlib

router = importlib.import_module("api.domains.turns.router")
from api.domains.turns.schemas import TurnCreate
from conversation.models.roundtrips import ConversationRoundtrip, ConversationRoundtripStatus


def test_turn_status_uses_main_execution_lifecycle(monkeypatch):
    roundtrip = SimpleNamespace(id=uuid4(), status=ConversationRoundtripStatus.PENDING)
    monkeypatch.setattr(router, "_execution_progress", lambda _: {"status": "running"})
    assert router._turn_status(roundtrip) == "running"

    monkeypatch.setattr(router, "_execution_progress", lambda _: {"status": "failed"})
    assert router._turn_status(roundtrip) == "failed"

    monkeypatch.setattr(router, "_execution_progress", lambda _: {"status": "waiting_for_input"})
    assert router._turn_status(roundtrip) == "waiting_for_input"


def test_completed_roundtrip_status_is_authoritative(monkeypatch):
    roundtrip = SimpleNamespace(id=uuid4(), status=ConversationRoundtripStatus.COMPLETED)
    monkeypatch.setattr(router, "_execution_progress", lambda _: {"status": "failed"})

    assert router._turn_status(roundtrip) == "completed"


def test_create_turn_persists_resolved_model_on_pending_roundtrip(monkeypatch):
    conversation_id = uuid4()
    roundtrip_id = uuid4()
    model = "test-planner-model"

    class FakeRepo:
        def __init__(self):
            self.created = None

        def get_conversation(self, requested_id):
            assert requested_id == conversation_id
            return SimpleNamespace(user_id="user-1")

        def create_pending_roundtrip(
            self,
            requested_id,
            query,
            *,
            model_provider=None,
            model=None,
            metadata=None,
            user_message_metadata=None,
        ):
            self.created = {
                "conversation_id": requested_id,
                "query": query,
                "model": model,
                "model_provider": model_provider,
                "metadata": metadata,
            }
            return ConversationRoundtrip(
                id=roundtrip_id,
                conversation_id=requested_id,
                message_index=0,
                metadata=metadata or {},
                model_provider=model_provider,
                model=model,
                status=ConversationRoundtripStatus.PENDING,
            )

        def list_roundtrips(self, *args, **kwargs):
            return []

        def list_messages(self, *args, **kwargs):
            return []

    repo = FakeRepo()
    background_tasks = SimpleNamespace(add_task=lambda *args, **kwargs: None)
    model_config_repo = SimpleNamespace(
        resolve=lambda requested_id: SimpleNamespace(
            provider="openai",
            model=model,
        )
    )

    monkeypatch.setattr(router, "get_conversation_repo", lambda: repo)
    monkeypatch.setattr(router, "get_conversation_model_config_repo", lambda: model_config_repo)
    monkeypatch.setattr(router, "get_asset_repo", lambda: SimpleNamespace(get_file=lambda *args, **kwargs: None))
    monkeypatch.setattr(router, "fetch_llm_trace_for_roundtrip", lambda _: [])

    turn = router.create_turn(
        conversation_id,
        TurnCreate(query="find products"),
        background_tasks,
        "user-1",
    )

    assert repo.created["model"] == model
    assert repo.created["model_provider"] == "openai"
    assert turn.model == model


def test_create_turn_persists_uploaded_file_context(monkeypatch):
    conversation_id = uuid4()
    roundtrip_id = uuid4()
    asset_id = uuid4()
    captured = {}

    class FakeRepo:
        def get_conversation(self, requested_id):
            return SimpleNamespace(user_id="user-1")

        def list_roundtrips(self, *args, **kwargs):
            return []

        def create_pending_roundtrip(self, requested_id, query, **kwargs):
            captured.update(query=query, kwargs=kwargs)
            return ConversationRoundtrip(
                id=roundtrip_id,
                conversation_id=requested_id,
                message_index=0,
                metadata=kwargs.get("metadata") or {},
                status=ConversationRoundtripStatus.PENDING,
            )

    class FakeAssetRepo:
        @staticmethod
        def get_file(requested_id, *, user_id, origin):
            assert requested_id == asset_id
            assert user_id == "user-1"
            assert origin == router.AssetOrigin.UPLOADED
            return SimpleNamespace(id=asset_id, name="photo.png", mime_type="image/png")

    monkeypatch.setattr(router, "get_conversation_repo", lambda: FakeRepo())
    monkeypatch.setattr(router, "get_asset_repo", lambda: FakeAssetRepo())
    monkeypatch.setattr(router, "get_conversation_model_config_repo", lambda: SimpleNamespace(
        resolve=lambda _: SimpleNamespace(provider="openai", model="test-model")
    ))
    monkeypatch.setattr(router, "fetch_llm_trace_for_roundtrip", lambda _: [])

    router.create_turn(
        conversation_id,
        TurnCreate(query="Describe this image", asset_ids=[asset_id]),
        SimpleNamespace(add_task=lambda *args, **kwargs: None),
        "user-1",
    )

    expected_attachment = {
        "attachments": [{
            "asset_id": str(asset_id),
            "filename": "photo.png",
            "content_type": "image/png",
        }]
    }
    assert captured["kwargs"]["metadata"] == expected_attachment
    assert captured["kwargs"]["user_message_metadata"] == expected_attachment


def test_create_turn_appends_steering_to_the_active_roundtrip(monkeypatch):
    conversation_id = uuid4()
    active_roundtrip = ConversationRoundtrip(
        id=uuid4(),
        conversation_id=conversation_id,
        message_index=1,
        status=ConversationRoundtripStatus.PENDING,
    )
    messages = []

    class FakeRepo:
        def get_conversation(self, requested_id):
            assert requested_id == conversation_id
            return SimpleNamespace(user_id="user-1")

        def list_roundtrips(self, *args, **kwargs):
            assert kwargs["include_active"] is True
            return [active_roundtrip]

    class FakeMessageRepo:
        def create_message(self, roundtrip_id, **kwargs):
            messages.append((roundtrip_id, kwargs))

    monkeypatch.setattr(router, "get_conversation_repo", lambda: FakeRepo())
    monkeypatch.setattr(router, "get_message_repo", lambda: FakeMessageRepo())
    monkeypatch.setattr(router, "_roundtrip_turn", lambda roundtrip: roundtrip)

    background_tasks = SimpleNamespace(add_task=lambda *args, **kwargs: None)
    result = router.create_turn(
        conversation_id,
        TurnCreate(query="Focus on Canadian options"),
        background_tasks,
        "user-1",
    )

    assert result is active_roundtrip
    assert messages == [
        (
            active_roundtrip.id,
            {
                "kind": "user",
                "role": "user",
                "content": "Focus on Canadian options",
                "metadata": {"steering": True},
            },
        )
    ]


def test_create_turn_appends_steering_to_a_waiting_roundtrip(monkeypatch):
    conversation_id = uuid4()
    waiting_roundtrip = ConversationRoundtrip(
        id=uuid4(),
        conversation_id=conversation_id,
        message_index=1,
        status=ConversationRoundtripStatus.WAITING_FOR_INPUT,
    )
    messages = []

    class FakeRepo:
        def get_conversation(self, requested_id):
            assert requested_id == conversation_id
            return SimpleNamespace(user_id="user-1")

        def list_roundtrips(self, *args, **kwargs):
            assert kwargs["include_active"] is True
            return [waiting_roundtrip]

    class FakeMessageRepo:
        def create_message(self, roundtrip_id, **kwargs):
            messages.append((roundtrip_id, kwargs))

    monkeypatch.setattr(router, "get_conversation_repo", lambda: FakeRepo())
    monkeypatch.setattr(router, "get_message_repo", lambda: FakeMessageRepo())
    monkeypatch.setattr(router, "_roundtrip_turn", lambda roundtrip: roundtrip)

    background_tasks = SimpleNamespace(add_task=lambda *args, **kwargs: None)
    result = router.create_turn(
        conversation_id,
        TurnCreate(query="Use the Canadian options instead"),
        background_tasks,
        "user-1",
    )

    assert result is waiting_roundtrip
    assert messages[0][0] == waiting_roundtrip.id
    assert messages[0][1]["metadata"] == {"steering": True}
