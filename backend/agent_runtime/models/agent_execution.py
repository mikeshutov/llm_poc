"""Execution bookkeeping, separate from an agent's inputs and working data."""
from dataclasses import dataclass, field
from uuid import UUID, uuid4
from agent_runtime.constants import NodeName

from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus, INITIAL_MESSAGE_CURSOR, UNSAVED_REVISION


@dataclass
class ExecutionState:
    id: UUID = field(default_factory=uuid4)
    parent_state_id: UUID | None = None
    message_cursor: int = INITIAL_MESSAGE_CURSOR
    status: AgentLifecycleStatus = AgentLifecycleStatus.PENDING
    revision: int = UNSAVED_REVISION


@dataclass
class ExecutionProgress:
    node: NodeName | None = None
    message: str = "Preparing your request"
