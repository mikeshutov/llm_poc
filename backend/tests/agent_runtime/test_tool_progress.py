from threading import current_thread

import pytest

from agent_runtime.execution.tool_executor import _tool_progress_message, run_executor
from agent_runtime.models.agent_lifecycle import ProgressPhase
from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY
from capabilities.registry.models import Tool
from capabilities.registry.constants import (
    TOOL_NAME_GENERIC_WEB_SEARCH, TOOL_NAME_WEB_FETCH, TOOL_NAME_ADD_CHECKPOINT,
)
from retrieval.evidence import ToolResult


@pytest.mark.parametrize("name,message", [
    (TOOL_NAME_GENERIC_WEB_SEARCH, "Searching the web"),
    (TOOL_NAME_WEB_FETCH, "Reading web pages"),
    (TOOL_NAME_ADD_CHECKPOINT, "Saving progress"),
])
def test_tool_definitions_own_their_progress_messages(name, message):
    assert GLOBAL_TOOL_REGISTRY.get(name).progress_message == message
    assert _tool_progress_message(name) == message


@pytest.mark.parametrize("name", ["math_calculate", "delegate", "not_registered"])
def test_unlabelled_and_unknown_tools_have_no_progress_message(name):
    assert _tool_progress_message(name) is None


@pytest.mark.parametrize("concurrent", [False, True])
@pytest.mark.parametrize("labels,batch_message", [
    (["Reading records", "Reading records"], "Reading records"),
    ([None, None], None),
    (["Reading records", "Checking sources"], "Reading records; Checking sources"),
    (["Reading records", None], "Reading records"),
    ([None, "Reading records"], "Reading records"),
])
def test_executor_uses_registered_progress_before_running_tools(
    tool_factory, plan_factory, plan_step_factory, agent_state_factory, record_agent_saves,
    monkeypatch, concurrent, labels, batch_message,
):
    names = [f"progress_tool_{index}" for index in range(len(labels))]
    for name, label in zip(names, labels):
        GLOBAL_TOOL_REGISTRY.register(Tool(
            tool_factory(name), progress_message=label, can_run_concurrently=concurrent,
        ))
    state = agent_state_factory(plan=plan_factory(steps=[
        plan_step_factory(id=f"E{index}", tool=name, args={}) for index, name in enumerate(names)
    ]))
    state.update_progress(ProgressPhase.REASONING, message="Existing progress")
    state.execution.revision = 1
    state.execution.message_cursor = 8
    saves = record_agent_saves()
    controller = current_thread()
    seen = []

    def execute(name, **kwargs):
        previous_labels = [label for label in labels[:names.index(name) + 1] if label]
        label = batch_message if concurrent else (previous_labels[-1] if previous_labels else None)
        phase = ProgressPhase.TOOLS if label else ProgressPhase.REASONING
        message = label or "Existing progress"
        assert state.progress.phase == phase
        assert state.progress.message == message
        assert saves[-1]["progress_message"] == message  # Saved before the call starts.
        assert (current_thread() is not controller) == concurrent
        seen.append(name)
        return ToolResult(result={"ok": True})

    monkeypatch.setattr("agent_runtime.execution.tool_executor.call_tool", execute)
    run_executor(state)
    assert sorted(seen) == sorted(names)
    assert all(row["message_cursor"] == 8 for row in saves)
    assert all(result.status == "completed" for result in state.direct_tool_results)


def test_runtime_progress_resets_the_previous_tool_label(agent_state_factory):
    state = agent_state_factory()
    state.update_progress(ProgressPhase.TOOLS, message="Reading records")
    state.update_progress(ProgressPhase.REASONING, message="Reviewing your request")
    assert state.progress.message == "Reviewing your request"


def test_tool_message_is_preserved_when_reloading(
    execution_state_factory, agent_state_row_factory, agent_state_repository_factory,
):
    state = execution_state_factory(message_cursor=8)
    state.update_progress(ProgressPhase.TOOLS, message="Reading records")
    repository, _ = agent_state_repository_factory(rows=[agent_state_row_factory(state)])
    restored = repository.load(state.execution.id, state_type=type(state),
                               resolve_tool=GLOBAL_TOOL_REGISTRY.get, llm=object())
    assert restored.progress.phase == ProgressPhase.TOOLS
    assert restored.progress.message == "Reading records"
    assert restored.execution.message_cursor == 8
