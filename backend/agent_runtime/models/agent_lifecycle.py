from enum import StrEnum


class AgentLifecycleStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_FOR_INPUT = "waiting_for_input"
    COMPLETED = "completed"
    FAILED = "failed"


class ProgressPhase(StrEnum):
    PREPARING = "preparing"
    DISCOVERY = "discovery"
    REASONING = "reasoning"
    PLANNING = "planning"
    EVALUATING = "evaluating"
    TOOLS = "tools"
    WAITING_FOR_INPUT = "waiting_for_input"
    COMPLETED = "completed"
    FAILED = "failed"


INITIAL_MESSAGE_CURSOR = -1
UNSAVED_REVISION = 0
