# Shared node / prompt identifiers
from enum import StrEnum


class NodeName(StrEnum):
    """Canonical producer IDs used by orchestration nodes and node logs."""

    LOAD_AGENTS = "load_agents"
    ENRICH_STATE = "enrich_state"
    MAIN_REQUEST_STRATEGY = "main_request_strategy"
    PLANNER = "planner"
    EXECUTOR = "execute_tools"
    EVALUATOR = "evaluator"
    VALIDATE_EXECUTION_RESULT = "validate_execution_result"
    SYNTHESIS = "synthesis"
    SYNTHESIZE = "synthesize"
    REASONER = "reasoner"
    ATTRIBUTE_DISCOVERY = "attribute_discovery"
    CAPABILITY_DISCOVERY = "capability_discovery"
    COMPLETION_EVALUATOR = "completion_evaluator"
    RERANKER = "reranker"
