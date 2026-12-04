from enum import StrEnum


class AgentLifecycleStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ProgressPhase(StrEnum):
    PREPARING = "preparing"
    DISCOVERY = "discovery"
    REASONING = "reasoning"
    PLANNING = "planning"
    EVALUATING = "evaluating"
    TOOLS = "tools"
    GATHERING = "gathering"
    SEARCH = "search"
    FETCH = "fetch"
    CHECKPOINT = "checkpoint"
    COMPLETED = "completed"
    FAILED = "failed"


PROGRESS_MESSAGES: dict[ProgressPhase, str] = {
    ProgressPhase.PREPARING: "Preparing your request",
    ProgressPhase.DISCOVERY: "Discovering available capabilities",
    ProgressPhase.REASONING: "Reviewing your request",
    ProgressPhase.PLANNING: "Planning your request",
    ProgressPhase.EVALUATING: "Checking the results",
    ProgressPhase.TOOLS: "Working on your request",
    ProgressPhase.GATHERING: "Gathering information",
    ProgressPhase.SEARCH: "Searching the web",
    ProgressPhase.FETCH: "Reading web pages",
    ProgressPhase.CHECKPOINT: "Saving progress",
    ProgressPhase.COMPLETED: "Request complete",
    ProgressPhase.FAILED: "Unable to complete your request",
}

INITIAL_MESSAGE_CURSOR = -1
UNSAVED_REVISION = 0
