from dataclasses import fields, replace

import pytest

from agent_runtime.models.agent_execution import ExecutionState, ExecutionProgress
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus, ProgressPhase, INITIAL_MESSAGE_CURSOR, UNSAVED_REVISION
from agent_runtime.models.agent_state import AgentState
from agent_runtime.persistence.errors import AgentStateRevisionConflict


def test_agent_state_groups_execution_and_progress(agent_state_factory):
    state = agent_state_factory()
    assert isinstance(state.execution, ExecutionState)
    assert isinstance(state.progress, ExecutionProgress)
    assert state.execution.message_cursor == INITIAL_MESSAGE_CURSOR
    assert state.execution.revision == UNSAVED_REVISION
    assert state.execution.parent_state_id is None
    assert state.execution.status == AgentLifecycleStatus.PENDING
    assert state.progress.phase == ProgressPhase.PREPARING
    assert not {
        "execution_id", "parent_state_id", "message_cursor", "revision", "status",
        "progress_phase", "progress_message",
    } & {item.name for item in fields(AgentState)}


def test_execution_groups_are_independent_by_default(agent_state_factory):
    first, second = agent_state_factory(), agent_state_factory()
    assert first.execution.id != second.execution.id
    assert first.execution is not second.execution
    assert first.progress is not second.progress
    first.execution.message_cursor = 12
    first.update_progress(ProgressPhase.TOOLS, message="Reading records")
    assert second.execution.message_cursor == INITIAL_MESSAGE_CURSOR
    assert second.progress.phase == ProgressPhase.PREPARING


def test_detached_writers_have_independent_revisions(execution_state_factory, record_agent_saves):
    current = execution_state_factory(revision=1)
    stale = replace(current, execution=replace(current.execution), progress=replace(current.progress))
    saves = record_agent_saves()
    current.save_state()
    with pytest.raises(AgentStateRevisionConflict):
        stale.save_state()
    assert current.execution.revision == 2
    assert stale.execution.revision == 1
    assert len(saves) == 1
