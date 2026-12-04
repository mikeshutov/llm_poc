import pytest

from agent_runtime.models.agent_checkpoint import Checkpoint
from agent_runtime.models.agent_profile import AgentExecutionStrategy
from capabilities.registry.tools import TOOL_CATEGORIES, CHECKPOINT_TOOLS


@pytest.fixture
def runtime_workspace(tmp_path, monkeypatch):
    """Route runtime file operations to one isolated workspace."""
    monkeypatch.setattr("assets.files.storage.conversation_workspace_path", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr("capabilities.adapters.workspace.files.conversation_workspace_path", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr("capabilities.adapters.workspace.files._workspace_root", lambda: tmp_path)
    return tmp_path


@pytest.fixture
def checkpoint_state_factory(agent_state_factory, agent_profile_factory, execution_context_factory):
    def create(*, profile=None, task="", entries=(), execution_context=None, history=(), **kwargs):
        state = agent_state_factory(
            profile=agent_profile_factory(
                name="checkpoint_agent", execution_strategy=AgentExecutionStrategy.REACT,
                excluded_categories=set(TOOL_CATEGORIES),
                static_tools=list(CHECKPOINT_TOOLS),
            ) if profile is None else profile,
            task=task,
            execution_context=(
                execution_context_factory(conversation_id="conversation-test")
                if execution_context is None else execution_context
            ),
            **kwargs,
        )
        state.reasoner_message_history = [message.model_copy(deep=True) for message in history]
        state.checkpoints.entries = [Checkpoint.model_validate(entry) for entry in entries]
        return state

    return create
