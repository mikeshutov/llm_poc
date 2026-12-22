from unittest.mock import Mock
from uuid import UUID
from agent_runtime.execution.message_history import sync_new_user_messages


def test_sync_new_user_messages_appends_messages_and_advances_cursor(
    execution_state_factory,
    conversation_message_factory,
    monkeypatch,
) -> None:
    state = execution_state_factory(message_cursor=4)
    roundtrip_id = state.execution_context.roundtrip_id
    steering_message = conversation_message_factory(message_index=7, content="Focus on the Canadian options.")
    repository = Mock()
    repository.list_messages.return_value = [steering_message]
    monkeypatch.setattr("agent_runtime.execution.message_history.get_message_repo", lambda: repository)

    sync_new_user_messages(state)

    assert state.execution_context.conversation_context.messages == [steering_message]
    assert state.execution.message_cursor == 7
    repository.list_messages.assert_called_once_with(
        roundtrip_id=UUID(roundtrip_id),
        include_internal=False,
        exclude_subagents=True,
        role="user",
    )
    assert state.inputs.task == "Focus on the Canadian options."


def test_sync_new_user_messages_does_not_duplicate_existing_messages(
    execution_state_factory,
    conversation_message_factory,
    monkeypatch,
) -> None:
    state = execution_state_factory(message_cursor=4)
    existing_message = conversation_message_factory(message_index=7, content="Focus on the Canadian options.")
    state.execution_context.conversation_context.messages.append(existing_message)
    repository = Mock()
    repository.list_messages.return_value = [existing_message]
    monkeypatch.setattr("agent_runtime.execution.message_history.get_message_repo", lambda: repository)

    sync_new_user_messages(state)

    assert state.execution_context.conversation_context.messages == [existing_message]
    assert state.execution.message_cursor == 7


def test_sync_new_user_messages_keeps_original_before_steering_message(
    execution_state_factory,
    conversation_message_factory,
    monkeypatch,
) -> None:
    state = execution_state_factory(message_cursor=4)
    original = conversation_message_factory(message_index=5, sequence=0, content="Find Canadian options.")
    steering = conversation_message_factory(message_index=7, sequence=1, content="Focus on Ontario.")
    repository = Mock()
    repository.list_messages.return_value = [steering, original]
    monkeypatch.setattr("agent_runtime.execution.message_history.get_message_repo", lambda: repository)

    sync_new_user_messages(state)

    assert [message.content for message in state.execution_context.conversation_context.messages] == [
        "Find Canadian options.",
        "Focus on Ontario.",
    ]
    assert state.inputs.task == "Focus on Ontario."
