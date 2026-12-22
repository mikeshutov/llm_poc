from __future__ import annotations

import re
from copy import deepcopy
from pathlib import PurePosixPath
from urllib.parse import unquote
from uuid import UUID

from agent_runtime.compaction import tool_result_for_prompt
from agent_runtime.models.agent_profile import AgentName, AgentProfile
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus
from agent_runtime.models.agent_inputs import AgentInputs
from agent_runtime.models.agent_state import AgentState
from agent_runtime.models.main_state import MainState
from agent_runtime.models.orchestrator_result import OrchestratorResult
from agent_runtime.models.synthesized_result import SynthesisResult, SynthesisResultBlock
from agent_runtime.context import bind_agent_context
from agents.main.agent import MainReasonerStrategy
from capabilities.discovery.discover_capabilities_tool import (
    CAPABILITY_DISCOVERY_TOOL,
)
from capabilities.tools.questions import ASK_QUESTIONS_TOOL
from capabilities.tools.workspace.files import FileScope, FileSearchArgs, file_search
from capabilities.registry.constants import TOOL_CATEGORY_FILE_MANAGEMENT, TOOL_CATEGORY_WRITING
from llm.conversation_model_config import MAIN_AGENT_MODEL_SCOPE
from retrieval.evidence_store import (
    build_evidence_bundle_from_tool_results,
    build_evidence_steps_from_tool_results,
    filter_evidence_steps,
)
from agent_runtime.synthesis.synthesis import _build_result_blocks
from assets.files.urls import LEGACY_MANAGED_FILES_PREFIX


_GENERATED_FILE_LINK = re.compile(
    rf"\]\(\s*(?:(?:sandbox:)?{re.escape(LEGACY_MANAGED_FILES_PREFIX)}|sandbox:/mnt/data/)"
    r"(?P<path>[^)\s]+)\s*\)",
    re.IGNORECASE,
)


def _file_name_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def _normalize_generated_file_links(
    result_blocks: list[SynthesisResultBlock],
    evidence_steps,
) -> list[SynthesisResultBlock]:
    """Replace model-invented sandbox links with canonical file evidence URLs."""
    file_urls: dict[str, str] = {}
    for step in evidence_steps:
        for evidence in step.evidence:
            urls = evidence.data.get("urls", [])
            evidence_url = next((entry.get("url", "") for entry in urls if isinstance(entry, dict) and entry.get("url")), "")
            if evidence.type != "file" or not evidence_url:
                continue
            file_urls[_file_name_key(str(evidence.data.get("title", "")))] = evidence_url

    fallback_url = next(iter(file_urls.values())) if len(file_urls) == 1 else ""

    def replace_link(match: re.Match[str]) -> str:
        filename = PurePosixPath(unquote(match.group("path"))).name
        canonical_url = file_urls.get(_file_name_key(filename), fallback_url)
        if not canonical_url:
            try:
                result = file_search.invoke(
                    FileSearchArgs(
                        regex=rf"^{re.escape(filename)}$",
                        scope=FileScope.ARTIFACT,
                        search_file_contents=False,
                    ).model_dump()
                )
            except Exception:
                result = None
            for evidence in getattr(result, "evidence", []):
                if _file_name_key(str(evidence.data.get("title", ""))) != _file_name_key(filename):
                    continue
                for entry in evidence.data.get("urls", []):
                    url = entry.get("url", "") if isinstance(entry, dict) else ""
                    if isinstance(url, str) and url.strip():
                        canonical_url = url.strip()
                        break
                if canonical_url:
                    break
        # Never expose model- or sandbox-generated filesystem links. A
        # downloadable link is valid only when it came from file evidence.
        return f"]({canonical_url})" if canonical_url else "]"

    return [
        block.model_copy(update={"content": _GENERATED_FILE_LINK.sub(replace_link, block.content)})
        for block in result_blocks
    ]


TOP_LEVEL_PROFILE = AgentProfile(
    name=AgentName.REQUEST_ORCHESTRATOR,
    scope=MAIN_AGENT_MODEL_SCOPE,
    version=3,
    description="Top-level request reasoner, coordinator, and executor.",
    excluded_categories={TOOL_CATEGORY_FILE_MANAGEMENT, TOOL_CATEGORY_WRITING},
    static_tools=[
        CAPABILITY_DISCOVERY_TOOL,
        ASK_QUESTIONS_TOOL,
    ],
    include_user_profile=True,
    default_available_agent_names={AgentName.DELEGATE},
)
TOP_LEVEL_STRATEGY = MainReasonerStrategy()


def initialize_request_agent_state(main_state: MainState) -> AgentState:
    if main_state.main_agent_state is None:
        profile = deepcopy(TOP_LEVEL_PROFILE)
        if not main_state.execution_context.allow_questions:
            profile.static_tools = [
                tool for tool in profile.static_tools if tool.name != ASK_QUESTIONS_TOOL.name
            ]
        profile.__post_init__()
        main_state.main_agent_state = AgentState.new(
            agent_profile=profile,
            inputs=AgentInputs.new(task=main_state.task, request_task=main_state.task),
            execution_context=main_state.execution_context,
            llm=main_state.llm,
        )
    return main_state.main_agent_state


def run_main_request_strategy(main_state: MainState) -> MainState:
    execution_state = initialize_request_agent_state(main_state)
    execution_state.inputs.discovered_capabilities = main_state.discovered_capabilities
    execution_state.inputs.discovered_attribute_types = list(main_state.discovered_attribute_types)
    with bind_agent_context(execution_state):
        execution_state = TOP_LEVEL_STRATEGY.run(
            execution_state, thread_id=execution_state.execution_context.conversation_id or "",
        )
    main_state.discovered_capabilities = execution_state.inputs.discovered_capabilities
    main_state.main_agent_state = execution_state
    if execution_state.execution.status == AgentLifecycleStatus.WAITING_FOR_INPUT:
        return main_state
    main_state.relevant_evidence_ids = list(execution_state.result.relevant_evidence_ids)
    main_state.plan = execution_state.node_states.planner.plan
    main_state.missing_information = []
    synthesis_result = execution_state.reasoner_result
    if synthesis_result is None:
        synthesis_result = SynthesisResult(
            result=[SynthesisResultBlock(content="I couldn't complete that request.")],
            next_question="Would you like me to try a different search or provide more details?",
            roundtrip_summary="The reasoner did not produce a final answer.",
        )
    tool_results = [tool_result_for_prompt(result) for result in main_state.gather_tool_results()]
    evidence_bundle = build_evidence_bundle_from_tool_results(tool_results)
    evidence_steps = build_evidence_steps_from_tool_results(
        tool_results,
        evidence_bundle.evidence_views_by_tool_call_id,
    )
    evidence_steps = filter_evidence_steps(evidence_steps, set(main_state.relevant_evidence_ids)) or evidence_steps
    result_blocks, used_evidence_ids = _build_result_blocks(synthesis_result, evidence_steps)
    result_blocks = _normalize_generated_file_links(result_blocks, evidence_steps)
    main_state.result = OrchestratorResult(
        agent_result=main_state.result.agent_result.copy(
            tool_call_ids=main_state.gather_tool_call_ids(),
            relevant_evidence_ids=list(main_state.relevant_evidence_ids),
            answer_status=execution_state.result.answer_status,
            execution_status=execution_state.result.execution_status,
        ),
        result_blocks=result_blocks,
        answer=[block.content for block in result_blocks],
        next_question=synthesis_result.next_question,
        roundtrip_summary=synthesis_result.roundtrip_summary,
        roundtrip_latency_ms=main_state.result.roundtrip_latency_ms,
    )
    main_state.relevant_evidence_ids = [UUID(value) for value in used_evidence_ids if _is_uuid(value)]
    return main_state


def _is_uuid(value: str) -> bool:
    try:
        UUID(value)
        return True
    except (ValueError, AttributeError, TypeError):
        return False
