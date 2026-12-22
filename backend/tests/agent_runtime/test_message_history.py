from unittest.mock import Mock
from uuid import UUID
from agent_runtime.execution.message_history import sync_new_messages


def test_sync_new_messages_appends_messages_and_advances_cursor(
    execution_state_factory,
    conversation_message_factory,
    monkeypatch,
) -> None:
    state = execution_state_factory(message_cursor=4, task="Original task")
    steering_message = conversation_message_factory(message_index=7, content="Focus on the Canadian options.")
    repository = Mock()
    repository.list_messages_after_index.return_value = [steering_message]
    monkeypatch.setattr("agent_runtime.execution.message_history.get_message_repo", lambda: repository)

    sync_new_messages(state)

    assert state.execution_context.conversation_context.messages == [steering_message]
    assert state.execution.message_cursor == 7
    assert state.inputs.task == "Original task"
    repository.list_messages_after_index.assert_called_once_with(
        conversation_id=UUID(state.execution_context.conversation_id),
        message_index=4,
    )


def test_sync_new_messages_does_nothing_when_there_are_no_new_messages(
    execution_state_factory,
    conversation_message_factory,
    monkeypatch,
) -> None:
    state = execution_state_factory(message_cursor=4, task="Original task")
    repository = Mock()
    repository.list_messages_after_index.return_value = []
    monkeypatch.setattr("agent_runtime.execution.message_history.get_message_repo", lambda: repository)

    sync_new_messages(state)

    assert state.execution_context.conversation_context.messages == []
    assert state.execution.message_cursor == 4


def test_sync_new_messages_keeps_original_before_steering_message(
    execution_state_factory,
    conversation_message_factory,
    monkeypatch,
) -> None:
    state = execution_state_factory(message_cursor=4)
    original = conversation_message_factory(message_index=5, sequence=0, content="Find Canadian options.")
    steering = conversation_message_factory(message_index=7, sequence=1, content="Focus on Ontario.")
    repository = Mock()
    repository.list_messages_after_index.return_value = [steering, original]
    monkeypatch.setattr("agent_runtime.execution.message_history.get_message_repo", lambda: repository)

    sync_new_messages(state)

    assert [message.content for message in state.execution_context.conversation_context.messages] == [
        "Find Canadian options.",
        "Focus on Ontario.",
    ]
    assert state.inputs.task == "Original task"
    assert state.execution.message_cursor == 7
    repository.list_messages_after_index.assert_called_once_with(
        conversation_id=UUID(state.execution_context.conversation_id),
        message_index=4,
    )
