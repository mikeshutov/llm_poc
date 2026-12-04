"""Save execution boundaries, never provider arguments or private reasoning as progress."""
from functools import wraps
from dataclasses import fields
from inspect import signature

from agent_runtime.context import bind_agent_context, current_agent_state
from agent_runtime.persistence.errors import AgentStatePersistenceError
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus, ProgressPhase
from agent_runtime.models.agent_state import AgentState


def persisted_operation(phase: ProgressPhase):
    def decorate(operation):
        operation_signature = signature(operation)

        @wraps(operation)
        def run(*args, **kwargs):
            arguments = operation_signature.bind(*args, **kwargs)
            state_parameter, state = next(
                (name, value) for name, value in arguments.arguments.items() if isinstance(value, AgentState)
            )
            owner = current_agent_state.get()
            if owner is not None and owner is not state and owner.execution_id == state.execution_id:
                # LangGraph reconstructs dataclass state at node boundaries. Keep
                # the execution owner's revision/current snapshot in sync, also
                # when a node raises instead of returning its state channels.
                for field in fields(state):
                    setattr(owner, field.name, getattr(state, field.name))
                arguments.arguments[state_parameter] = owner
                state = owner
            if state.revision:
                state.status = AgentLifecycleStatus.RUNNING
                state.update_progress(phase)
            with bind_agent_context(state):
                try:
                    result = operation(*arguments.args, **arguments.kwargs)
                except AgentStatePersistenceError:
                    raise
                except Exception:
                    if state.revision:
                        state.finish_execution(failed=True)
                    raise
            if result.revision:
                result.save_state()
            return result
        return run
    return decorate
