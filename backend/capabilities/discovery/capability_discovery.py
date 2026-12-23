from __future__ import annotations

import math
import os
import re
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Collection
from typing import Any

from llm.clients.embeddings import embed_text
from agent_runtime.models.agent_state import AgentState
from agent_runtime.models.agent_profile import AgentKind, AgentName
from capabilities.discovery.models import (
    AvailableAgent,
    AvailableTool,
    CapabilityDiscoveryResult,
    AvailableSkill,
)
from capabilities.registry.repository.repo_factory import get_tool_registry_repo
from capabilities.registry.repository.repo_factory import get_skill_repo
from capabilities.registry.tools import TOOL_CATEGORIES
from capabilities.registry.discovery_metadata import DISCOVERY_METADATA
from common.logging import record_node_log
from agent_runtime.constants import NodeName
from agents.models.agent import AgentType
from agents.discovery.agent_selection_query import build_agent_selection_query
from agents.repository.repo_factory import get_agent_repo

MAX_DISCOVERED_CAPABILITIES = 5
RUNTIME_DISCOVERY_TOOL_NAME = "discover_capabilities"
STATIC_CAPABILITY_TOOL_NAMES = {
    RUNTIME_DISCOVERY_TOOL_NAME,
    "user_update_names",
    "user_update_tone",
    "user_upsert_attribute",
}
RETRIEVAL_K = max(
    MAX_DISCOVERED_CAPABILITIES,
    int(os.getenv("CAPABILITY_DISCOVERY_RETRIEVAL_TOP_K", "20")),
)
TOP_K = min(
    MAX_DISCOVERED_CAPABILITIES,
    max(1, int(os.getenv("CAPABILITY_DISCOVERY_TOP_K", str(MAX_DISCOVERED_CAPABILITIES)))),
)
SKILL_TOP_K = max(1, int(os.getenv("CAPABILITY_DISCOVERY_SKILL_TOP_K", "3")))
SKILL_MAX_DISTANCE = max(
    0.0,
    float(os.getenv("CAPABILITY_DISCOVERY_SKILL_MAX_DISTANCE", "0.5")),
)
SEMANTIC_WEIGHT = float(os.getenv("CAPABILITY_DISCOVERY_SEMANTIC_WEIGHT", "1.0"))
BM25_WEIGHT = float(os.getenv("CAPABILITY_DISCOVERY_BM25_WEIGHT", "0.7"))
RRF_K = max(1, int(os.getenv("CAPABILITY_DISCOVERY_RRF_K", "60")))
BM25_K1 = float(os.getenv("CAPABILITY_DISCOVERY_BM25_K1", "1.2"))
BM25_B = float(os.getenv("CAPABILITY_DISCOVERY_BM25_B", "0.75"))
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return -1.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return -1.0
    return dot / (left_norm * right_norm)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.lower())


def _bm25_rank(query: str, candidates: list[tuple[str, str, Any]]) -> list[tuple[float, int, str]]:
    """Rank candidates lexically using BM25."""
    query_terms = _tokenize(query)
    if not query_terms or not candidates:
        return []
    documents = [(candidate_id, _tokenize(text)) for candidate_id, text, _ in candidates]
    document_frequency: dict[str, int] = {}
    for _, terms in documents:
        for term in set(terms):
            document_frequency[term] = document_frequency.get(term, 0) + 1
    average_length = sum(len(terms) for _, terms in documents) / len(documents)
    if average_length == 0:
        return []

    query_frequency = {term: query_terms.count(term) for term in set(query_terms)}
    scored: list[tuple[float, int, str]] = []
    for index, (candidate_id, terms) in enumerate(documents):
        term_frequency = {term: terms.count(term) for term in query_frequency}
        normalization = 1 - BM25_B + BM25_B * len(terms) / average_length
        score = 0.0
        for term, qtf in query_frequency.items():
            tf = term_frequency[term]
            if not tf:
                continue
            df = document_frequency.get(term, 0)
            idf = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
            score += idf * (tf * (BM25_K1 + 1) / (tf + BM25_K1 * normalization)) * qtf
        if score > 0:
            scored.append((score, index, candidate_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored


def _semantic_rank(
    query_embedding: list[float] | None, candidates: list[tuple[str, str, Any]]
) -> list[tuple[float, int, str]]:
    if query_embedding is None:
        return []
    ranked: list[tuple[float, int, str]] = []
    for index, (candidate_id, searchable_text, _) in enumerate(candidates):
        score = _similarity(
            query_embedding,
            embed_text(searchable_text),
        )
        ranked.append((score, index, candidate_id))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return ranked[:RETRIEVAL_K]


def _rrf_rank(
    candidate_ids: list[str],
    ranked_lists: list[tuple[float, list[tuple[float, int, str]]]],
) -> list[str]:
    """Fuse ranked lists with weighted reciprocal rank fusion."""
    original_order = {candidate_id: index for index, candidate_id in enumerate(candidate_ids)}
    scores: dict[str, float] = {}
    for weight, ranked in ranked_lists:
        if weight <= 0:
            continue
        for rank, (_, _, candidate_id) in enumerate(ranked, start=1):
            scores[candidate_id] = scores.get(candidate_id, 0.0) + weight / (RRF_K + rank)
    return sorted(scores, key=lambda candidate_id: (-scores[candidate_id], original_order[candidate_id]))


def _rerank_candidates(
    query: str,
    candidates: list[tuple[str, str, Any]],
    semantic_rank: list[tuple[float, int, str]],
) -> list[tuple[float, Any]]:
    lexical_rank = _bm25_rank(query, candidates)
    scope_rank = _bm25_rank(query, [
        (candidate_id, " ".join(DISCOVERY_METADATA[candidate_id].scope_terms), value)
        for candidate_id, _, value in candidates if candidate_id in DISCOVERY_METADATA
    ])
    ranked_ids = _rrf_rank(
        [candidate_id for candidate_id, _, _ in candidates],
        [(SEMANTIC_WEIGHT, semantic_rank), (BM25_WEIGHT, lexical_rank), (BM25_WEIGHT, scope_rank)],
    )
    values = {candidate_id: value for candidate_id, _, value in candidates}
    return [(0.0, values[candidate_id]) for candidate_id in ranked_ids[:TOP_K]]


def _rank_candidates(
    query: str,
    query_embedding: list[float] | None,
    candidates: list[tuple[str, str, Any]],
) -> list[tuple[float, Any]]:
    semantic_rank = _semantic_rank(query_embedding, candidates) if query_embedding is not None else []
    return _rerank_candidates(query, candidates, semantic_rank)


def _build_tool_candidates() -> list[tuple[str, str, AvailableTool]]:
    candidates: list[tuple[str, str, AvailableTool]] = []
    for category in TOOL_CATEGORIES.values():
        for tool in sorted(category.tools, key=lambda candidate: candidate.name):
            if tool.name in STATIC_CAPABILITY_TOOL_NAMES:
                continue
            available_tool = AvailableTool(
                name=tool.name,
                    title=tool.discovery_metadata.title,
                    category=tool.discovery_metadata.category,
                description=tool.description,
            )
            candidates.append(
                (
                    tool.name,
                    tool.discovery_metadata.embedding_text(tool.name),
                    available_tool,
                )
            )
    return candidates


def _discover_persisted_tools(
    query: str,
    query_embedding: list[float] | None,
    allowed_tool_names: Collection[str] | None = None,
) -> list[tuple[float, AvailableTool]]:
    if query_embedding is None:
        return []
    registered_tools = get_tool_registry_repo().list_tools(
        query_embedding=query_embedding,
        limit=RETRIEVAL_K,
    )
    candidates: list[tuple[str, str, AvailableTool]] = []
    for tool in registered_tools:
        if allowed_tool_names is not None and tool.name not in allowed_tool_names:
            continue
        if tool.name in STATIC_CAPABILITY_TOOL_NAMES:
            continue
        metadata = getattr(tool, "metadata", {}) or {}
        title = metadata.get("title", "")
        category = metadata.get("category", "")
        scope_terms = metadata.get("scope_terms", [])
        if not isinstance(scope_terms, list | tuple):
            scope_terms = []
        searchable_text = " ".join(
            part
            for part in (tool.name, title, category, tool.description, *scope_terms)
            if isinstance(part, str) and part
        )
        if tool.name in DISCOVERY_METADATA:
            # Rank capabilities, not the execution schema boilerplate shared by tools.
            searchable_text = DISCOVERY_METADATA[tool.name].embedding_text(tool.name)
        candidates.append(
            (
                tool.name,
                searchable_text,
                AvailableTool(
                    name=tool.name,
                    title=title,
                    category=category,
                    description=tool.description,
                ),
            )
        )

    # The vector query supplies the semantic ordering; BM25 adds exact-term
    # precision within that candidate set before the final TOP_K cutoff.
    semantic_rank = [
        (0.0, index, candidate_id)
        for index, (candidate_id, _, _) in enumerate(candidates)
    ]
    return _rerank_candidates(query, candidates, semantic_rank)


def _discover_agent_profiles(
    state: AgentState,
    query_embedding: list[float] | None,
) -> list[Any]:
    from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY, AgentTool, register_default_tools

    register_default_tools()
    profiles_by_name = {
        tool.name: tool.agent_profile
        for tool in GLOBAL_TOOL_REGISTRY.list_tools(user_id=state.execution_context.user_profile.user_id)
        if isinstance(tool, AgentTool)
    }
    try:
        repository = get_agent_repo()
        for agent in repository.list_agents(agent_type=AgentType.SYSTEM):
            profile = profiles_by_name.get(agent.name) or agent.to_agent_profile()
            profiles_by_name[profile.name] = profile

        user_id = (state.execution_context.user_profile.user_id or "").strip()
        if user_id and query_embedding is not None:
            for agent in repository.list_agents(
                user_id=user_id,
                agent_type=AgentType.USER,
                is_active=True,
                query_embedding=query_embedding,
            ):
                profiles_by_name[agent.name] = agent.to_agent_profile()
    except Exception as exc:
        record_node_log(
            node_name=NodeName.CAPABILITY_DISCOVERY,
            stage="agent_lookup",
            event_type="capability_discovery",
            level="warning",
            message="Persisted agent capability lookup failed; using built-in candidates",
            roundtrip_id=state.execution_context.roundtrip_id,
            payload={"error": str(exc), "fallback": True},
        )
    return [
        profile for profile in profiles_by_name.values()
        if profile.name != AgentName.RESEARCH or profile.kind == AgentKind.USER_AGENT
    ]


def _build_agent_candidates(agent_profiles: list[Any]) -> list[tuple[str, str, AvailableAgent]]:
    candidates: list[tuple[str, str, AvailableAgent]] = []
    for profile in agent_profiles:
        if not profile.delegatable:
            continue
        available_agent = AvailableAgent(
            agent=profile.name,
            description=profile.description,
            tools=sorted(profile.tool_names),
        )
        searchable_text = " ".join(
            [
                profile.name,
                profile.description,
                " ".join(profile.tool_names),
            ]
        )
        candidates.append((profile.name, searchable_text, available_agent))
    return candidates


def capability_discovery(
    state: AgentState,
    *,
    include_agents: bool = True,
    query: str | None = None,
    allowed_tool_names: Collection[str] | None = None,
) -> CapabilityDiscoveryResult:
    """Find concrete capabilities relevant to the current request.

    Discovery uses the active agent's permissions and execution context.
    """
    query = (query or build_agent_selection_query(
        current_user_request=state.inputs.task,
        conversation_context=state.execution_context.conversation_context,
    )).strip()
    embedding_started_at = perf_counter()
    try:
        query_embedding = embed_text(query)
    except Exception as exc:
        query_embedding = None
        record_node_log(
            node_name=NodeName.CAPABILITY_DISCOVERY,
            stage="embedding",
            event_type="capability_discovery",
            level="warning",
            message="Capability discovery embedding failed",
            roundtrip_id=state.execution_context.roundtrip_id,
            payload={"query": query, "error": str(exc)},
            duration_ms=int((perf_counter() - embedding_started_at) * 1000),
        )

    tool_candidates = _build_tool_candidates()
    if allowed_tool_names is not None:
        tool_candidates = [candidate for candidate in tool_candidates if candidate[0] in allowed_tool_names]
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="capability-discovery") as executor:
        tool_future = executor.submit(_discover_persisted_tools, query, query_embedding, allowed_tool_names)
        skill_future = executor.submit(
            _discover_skills, query_embedding,
        )
        agent_future = executor.submit(
            _discover_agent_profiles,
            state,
            query_embedding,
        ) if include_agents else None
        try:
            tool_matches = tool_future.result()
        except Exception as exc:
            record_node_log(
                node_name=NodeName.CAPABILITY_DISCOVERY,
                stage="tool_lookup",
                event_type="capability_discovery",
                level="warning",
                message="Persisted tool capability lookup failed; using fallback",
                roundtrip_id=state.execution_context.roundtrip_id,
                payload={"query": query, "error": str(exc), "fallback": True},
            )
            tool_matches = []
        agent_profiles = agent_future.result() if agent_future is not None else []
        try:
            skill_matches = skill_future.result() if skill_future is not None else []
        except Exception as exc:
            record_node_log(
                node_name=NodeName.CAPABILITY_DISCOVERY,
                stage="skill_lookup",
                event_type="capability_discovery",
                level="warning",
                message="Skill lookup failed; continuing without skill guidance",
                roundtrip_id=state.execution_context.roundtrip_id,
                payload={"query": query, "error": str(exc), "fallback": True},
            )
            skill_matches = []
        agent_candidates = _build_agent_candidates(agent_profiles)
        agent_matches = _rank_candidates(query, query_embedding, agent_candidates)

    # Preserve a useful discovery result for a query with no lexical or
    # semantic hit, while applying TOP_K to the fallback.
    if not tool_matches:
        tool_matches = _rank_candidates(query, None, tool_candidates)
    if not agent_matches:
        agent_matches = [(0.0, value) for _, _, value in agent_candidates[:TOP_K]]

    result = CapabilityDiscoveryResult(
        agents=[value for _, value in agent_matches],
        tools=[value for _, value in tool_matches],
        skills=skill_matches,
    )
    if include_agents:
        selected_agent_names = {agent.agent for agent in result.agents}
        from capabilities.registry.global_registry import register_agent_tools

        selected_profiles = [profile for profile in agent_profiles if profile.name in selected_agent_names]
        register_agent_tools(selected_profiles, user_id=state.execution_context.user_profile.user_id)
    record_node_log(
        node_name=NodeName.CAPABILITY_DISCOVERY,
        stage="enrich_state",
        event_type="capability_discovery",
        message="Capability discovery completed",
        roundtrip_id=state.execution_context.roundtrip_id,
        payload={
            "query": query,
            "discovered_tools": [tool.name for tool in result.tools],
            "discovered_agents": [agent.agent for agent in result.agents],
            "tool_count": len(result.tools),
            "agent_count": len(result.agents),
            "discovered_skills": [skill.name for skill in result.skills],
            "skill_count": len(result.skills),
        },
        duration_ms=int((perf_counter() - embedding_started_at) * 1000),
    )
    return result


def _discover_skills(
    query_embedding: list[float] | None,
) -> list[AvailableSkill]:
    repository = get_skill_repo()
    skills = (
        repository.list_skills(
            query_embedding=query_embedding,
            is_active=True,
            limit=SKILL_TOP_K,
            max_distance=SKILL_MAX_DISTANCE,
        )
        if query_embedding is not None
        else []
    )
    if not skills:
        skills = repository.list_skills(
            is_active=True,
            limit=SKILL_TOP_K,
        )
    return [
        AvailableSkill(
            name=skill.name,
            description=skill.description,
            instructions=skill.instructions,
        )
        for skill in skills
    ]
