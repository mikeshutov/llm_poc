from contextlib import nullcontext
from inspect import unwrap
from types import SimpleNamespace
from unittest.mock import Mock

from agent_runtime.models.agent_profile import DEFAULT_MAX_TURNS, AgentExecutionStrategy
from rendering import sidebar


def test_agent_create_dialog_uses_the_runtime_turn_limit_default(monkeypatch):
    ui = Mock()
    ui.session_state = {sidebar.USER_AGENTS_CREATE_MODE_KEY: True}
    ui.columns.side_effect = lambda sizes, **kwargs: [nullcontext() for _ in range(sizes if isinstance(sizes, int) else len(sizes))]
    ui.button.return_value = False
    ui.text_input.return_value = "helper"
    ui.text_area.return_value = "Help with the task"
    ui.selectbox.return_value = AgentExecutionStrategy.REACT.value
    ui.multiselect.return_value = []
    ui.number_input.return_value = DEFAULT_MAX_TURNS
    monkeypatch.setattr(sidebar, "st", ui)
    monkeypatch.setattr(sidebar, "get_agent_repo", lambda: SimpleNamespace(list_for_user=lambda *args, **kwargs: []))
    monkeypatch.setattr(sidebar, "_build_user_agent_model_config_inputs", lambda **kwargs: [])

    unwrap(sidebar.render_user_agents_dialog)("alice")

    ui.number_input.assert_called_once()
    assert ui.number_input.call_args.args == ("Max turns",)
    assert ui.number_input.call_args.kwargs["value"] == DEFAULT_MAX_TURNS
