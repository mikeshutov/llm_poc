from enum import StrEnum


class LogStage(StrEnum):
    """Stable execution stages used by persisted node diagnostics."""

    DISCOVERY = "discovery"
    EMBEDDING = "embedding"
    ENRICHMENT = "enrichment"
    EVALUATE = "evaluate"
    COMPLETION_GATE = "completion_gate"
    INVOKE = "invoke"
    TOOL_CALL = "tool_call"
    PARSE = "parse"
    REGISTRY = "registry"
    CACHE = "cache"
    AGENT_LOOKUP = "agent_lookup"
    TOOL_LOOKUP = "tool_lookup"
    RUNTIME_TOOL = "runtime_tool"
    ENRICH_STATE = "enrich_state"
    SUMMARY = "summary"


class LogEventType(StrEnum):
    """Stable event categories used by persisted node diagnostics."""

    LIFECYCLE = "lifecycle"
    LLM_CALL = "llm_call"
    PROFILE_LOAD = "profile_load"
    PLAN = "plan"
    TOOL_CALL = "tool_call"
    EXECUTION_RESULT = "execution_result"
    RERANKER_CALL = "reranker_call"
    AGENT_DISCOVERY = "agent_discovery"
    CAPABILITY_DISCOVERY = "capability_discovery"
    CAPABILITY_DISCOVERY_TOOL = "capability_discovery_tool"
    ATTRIBUTE_DISCOVERY = "attribute_discovery"
    STATE_ENRICHMENT = "state_enrichment"
    TOOL_REGISTRY = "tool_registry"
    TOOL_EXECUTION = "tool_execution"
    COMPLETION_EVALUATION = "completion_evaluation"
    REASONER_FAILURE = "reasoner_failure"
    SYNTHESIS_PARSE_FAILURE = "synthesis_parse_failure"

