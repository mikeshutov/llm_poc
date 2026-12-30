from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections.abc import Collection
from copy import deepcopy
from contextvars import copy_context
from dataclasses import dataclass
from pathlib import PurePosixPath
from time import perf_counter
from typing import Any
from uuid import UUID

from langsmith import traceable
from pydantic import ValidationError

from common.constants import JSON_MODE
from common.data import bounded_json_value
from common.signatures import build_signature
from common.logging import compact_trace_inputs, compact_trace_outputs, record_node_log
from agent_runtime.constants import NodeName
from agent_runtime.models.agent_inputs import AgentInputs
from agent_runtime.models.agent_state import AgentState
from agent_runtime.models.agent_checkpoint import AgentArtifact, AgentToolResult
from agent_runtime.models.agent_result import AnswerStatus, ExecutionStatus
from agent_runtime.models.decision import DecisionStatus
from agent_runtime.models.agent_profile import AgentExecutionStrategy, AgentName
from retrieval.evidence import EvidenceView, ToolOutcome, ToolOutcomeStatus, ToolResult
from agent_runtime.models.plan import Plan
from agent_runtime.models.plan import PlanStep
from agent_runtime.context import bind_agent_context
from agent_runtime.persistence.errors import AgentStatePersistenceError
from agent_runtime.persistence.lifecycle import persisted_operation
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus
from agent_runtime.tool_manager import ToolManager
from agent_runtime.models.agent_question import QUESTION_TOOL_NAME
from capabilities.registry.global_registry import (
    GLOBAL_TOOL_REGISTRY,
    AgentTool,
    UnknownToolError,
    call_tool,
    register_default_tools,
)
from capabilities.registry.repository.message_repository import MessageToolRepository
from capabilities.registry.constants import (
    TOOL_NAME_FILE_PROMOTE,
    TOOL_NAME_UPDATE_AGENT_STATE,
)
from common.scoped_ids import ITEM_TYPE_EVIDENCE

from agent_runtime.execution.message_history import (
    append_evidence_retrieval_message,
    append_execution_messages,
)
from capabilities.discovery.capability_discovery import capability_discovery
from llm.chat_models import build_llm_for_stage
from llm.conversation_model_config import PLANNER_STAGE

MAX_IDENTICAL_TOOL_CALLS = 2


@dataclass(frozen=True)
class StepExecutionResult:
    step: PlanStep
    args: dict[str, Any]
    output: ToolResult
    error_text: str = ""
    rejection_reason: str = ""
    latency_ms: int = 0

    @property
    def status(self) -> str:
        return self.output.status


def _substitute_refs(obj, results: dict):
    if isinstance(obj, str):
        if obj.startswith("#E"):
            raw_step_id = obj[1:]
            referenced = results.get(raw_step_id, obj)
            if isinstance(referenced, ToolResult):
                return referenced.result
            return referenced
        return obj
    if isinstance(obj, list):
        return [_substitute_refs(x, results) for x in obj]
    if isinstance(obj, dict):
        return {k: _substitute_refs(v, results) for k, v in obj.items()}
    return obj


def _tool_results_by_local_step_id(agent_state: AgentState) -> dict[str, ToolResult]:
    planner_state = agent_state.node_states.planner
    plan = planner_state.plan
    if plan is None:
        return {}
    results_by_plan_step_id = {
        tool_result.plan_step_id: tool_result
        for tool_result in agent_state.gather_tool_results()
        if tool_result.plan_step_id is not None
    }
    tool_results_by_local_step_id: dict[str, ToolResult] = {}
    for step in plan.steps:
        tool_result = results_by_plan_step_id.get(step.db_id)
        if tool_result is not None:
            tool_results_by_local_step_id[step.id] = tool_result
    return tool_results_by_local_step_id


def execute_step(
    step: PlanStep,
    *,
    tool_results_by_step_id: dict[str, ToolResult],
    allowed_tool_names: Collection[str] | None,
    resolved_args: dict[str, Any] | None = None,
    rejection_reason: str = "",
) -> StepExecutionResult:
    args = resolved_args if resolved_args is not None else _substitute_refs(step.args, tool_results_by_step_id)
    started_at = perf_counter()
    if rejection_reason:
        is_duplicate = "already made in this agent run" in rejection_reason
        output = ToolResult.error(
            rejection_reason,
            status="duplicate" if is_duplicate else "rejected",
        )
    else:
        try:
            output = call_tool(name=step.tool, tool_input=args, allowed_tool_names=allowed_tool_names)
        except AgentStatePersistenceError:
            raise
        except ValidationError as e:
            error_text = f"Invalid arguments for tool '{step.tool}': {e.errors(include_url=False)}"
            output = ToolResult(
                result={"error": error_text},
                evidence=[],
            )
        except Exception as e:
            error_text = f"Tool '{step.tool}' failed: {e}"
            output = ToolResult(
                result={"error": error_text, "tool": step.tool},
                evidence=[],
            )
    if not isinstance(output, ToolResult):
        output = ToolResult(result=output, evidence=[])
    output = output.model_copy(update={"tool_name": step.tool, "plan_step_id": step.db_id})
    result_status = output.status
    error_text = ""
    if result_status in {"error", "rejected"}:
        payload = output.result if isinstance(output.result, dict) else {}
        error_text = str(payload.get("error") or payload.get("error_message") or (
            output.state.reason if output.state is not None else None
        ) or f"Tool '{step.tool}' reported {result_status}.")
        if result_status == "rejected":
            rejection_reason = error_text
    latency_ms = int((perf_counter() - started_at) * 1000)

    return StepExecutionResult(
        step=step,
        args=args,
        output=output,
        error_text=error_text,
        rejection_reason=rejection_reason,
        latency_ms=latency_ms,
    )


def execute_agent_tool(
    agent_state: AgentState, agent_name: str, args: dict[str, Any], *, tool_name: str | None = None,
) -> ToolResult:
    """Run an agent-backed registry tool and return the common tool result."""
    if not agent_state.agent_profile.can_delegate_agents:
        return ToolResult.error(
            f"Agent '{agent_state.agent_profile.name}' is not allowed to delegate agents.",
            status="rejected",
        )
    if agent_name == agent_state.agent_profile.name:
        return ToolResult.error(f"Agent '{agent_name}' cannot delegate to itself.", status="rejected")

    try:
        delegated_tool = GLOBAL_TOOL_REGISTRY.get(agent_name, user_id=agent_state.execution_context.user_profile.user_id)
    except UnknownToolError:
        return ToolResult.error(f"Delegated agent '{agent_name}' is not available.", status="rejected")
    if tool_name is not None:
        facade = agent_state.agent_profile.tools_by_name.get(tool_name)
        authorized = (
            facade is not None
            and (getattr(facade, "metadata", None) or {}).get("agent_name") == agent_name
        )
    else:
        authorized = agent_name in {
            tool.name for tool in ToolManager().get_eligible_agent_tools(agent_state)
        }
    if not isinstance(delegated_tool, AgentTool) or not authorized:
        return ToolResult.error(f"Delegated agent '{agent_name}' is not available.", status="rejected")

    from agents.registry import agent_registry

    profile = delegated_tool.agent_profile
    delegated_execution_context = deepcopy(agent_state.execution_context)
    delegated_execution_context.conversation_context.messages = [
        message
        for message in delegated_execution_context.conversation_context.messages
        if not message.metadata.get("steering")
    ]
    delegated_run = AgentState.new(
        agent_profile=profile,
        execution_context=delegated_execution_context,
        llm=build_llm_for_stage(
            execution_context=agent_state.execution_context, llm=agent_state.llm,
            agent=profile.scope, stage=PLANNER_STAGE, agent_profile=profile,
            reuse_llm_for_agent_scope=agent_state.resolve_agent_scope(),
        ),
        inputs=AgentInputs.new(
            task=args["task"],
            request_task=agent_state.inputs.request_task,
            evidence_ids=args.get("evidence_ids", []),
        ),
    )
    delegated_run.execution.parent_state_id = agent_state.execution.id
    delegated_run.execution.message_cursor = agent_state.execution.message_cursor
    agent_state.substates[delegated_run.execution.id] = delegated_run
    if agent_state.execution.revision:
        delegated_run.save_state()
        delegated_run.execution.status = AgentLifecycleStatus.RUNNING
        delegated_run.update_progress(NodeName.CAPABILITY_DISCOVERY, message="Discovering available capabilities")
    with bind_agent_context(delegated_run):
        try:
            append_evidence_retrieval_message(delegated_run, args.get("evidence_ids", []))
            if delegated_run.agent_profile.execution_strategy == AgentExecutionStrategy.REACT:
                delegated_run.inputs.discovered_capabilities = capability_discovery(
                    delegated_run, include_agents=False, query=delegated_run.inputs.task,
                    allowed_tool_names=ToolManager().get_tool_names(
                        ToolManager().get_available_tools(delegated_run),
                    ),
                )
            completed = agent_registry.get(profile)(delegated_run)
        except AgentStatePersistenceError:
            raise
        except Exception as exc:
            delegated_run.result = delegated_run.result.copy(
                answer_status=AnswerStatus.FAILED, execution_status=ExecutionStatus.FAILED,
            )
            delegated_run.finish_execution(failed=True)
            return _agent_completion_result(
                agent_name=agent_name, state=delegated_run, error=str(exc),
            )
    agent_state.substates[completed.execution.id] = completed
    completed.finish_execution()
    return _agent_completion_result(
        agent_name=agent_name,
        state=completed,
    )


def _record_step_result(
    agent_state: AgentState,
    *,
    plan: Plan | None,
    tool_repo: MessageToolRepository | None,
    iteration_number: int,
    execution_result: StepExecutionResult,
    scoped_id_repository=None,
) -> None:
    execution_context = agent_state.execution_context
    step = execution_result.step
    if execution_result.status == ToolOutcomeStatus.COMPLETED and step.tool != TOOL_NAME_UPDATE_AGENT_STATE:
        agent_state.tool_state.record_completed_call()
    output = execution_result.output.model_copy(update={
        "tool_name": step.tool,
        "plan_step_id": step.db_id,
        "iteration": iteration_number,
        "hypothesis": step.hypothesis,
        "call_metadata": step.metadata,
    })
    if output.evidence and execution_context.roundtrip_id and scoped_id_repository is not None:
        parameters = [
            (execution_context.conversation_id, execution_context.roundtrip_id, index)
            for index, _ in enumerate(output.evidence, start=1)
        ]
        scoped_ids = scoped_id_repository.ensure_scoped_ids(
            ITEM_TYPE_EVIDENCE,
            [str(item.canonical_id or item.id) for item in output.evidence],
            parameters=parameters,
            user_id=execution_context.user_profile.user_id,
        )
        output = output.model_copy(update={
            "evidence": [
                item.model_copy(update={
                    "id": scoped_ids.get(str(item.canonical_id or item.id), item.id),
                    "canonical_id": str(item.canonical_id or item.id),
                })
                for item in output.evidence
            ]
        })
    if tool_repo is None:
        agent_state.tool_state.add_direct_result(output)
    evidence_count = len(output.evidence)
    status = execution_result.status
    record_node_log(
        roundtrip_id=execution_context.roundtrip_id,
        node_name=NodeName.EXECUTOR,
        stage="tool_call",
        event_type="tool_execution",
        level="error" if status == "error" else ("warning" if status == "rejected" else "info"),
        message=f"Tool execution {status}",
        payload={
            "tool_name": step.tool,
            "step_id": step.id,
            "plan_step_id": step.db_id,
            "status": status,
            "argument_keys": sorted(execution_result.args),
            "argument_preview": bounded_json_value(execution_result.args, max_bytes=4_000),
            "evidence_count": evidence_count,
            "error": execution_result.error_text[:2_000],
            "rejection_reason": execution_result.rejection_reason[:2_000],
        },
        duration_ms=execution_result.latency_ms,
    )
    if tool_repo and execution_context.roundtrip_id:
        tool_call_id = tool_repo.append_tool_call(
            execution_context.roundtrip_id,
            plan,
            step,
            input_payload=execution_result.args,
            output_payload=output,
            evidence=output.evidence,
            error_message=execution_result.error_text or None,
            duration_ms=execution_result.latency_ms,
            status=status,
            is_subagent=agent_state.agent_profile.name != AgentName.REQUEST_ORCHESTRATOR,
            subagent_name=(
                agent_state.agent_profile.name
                if agent_state.agent_profile.name != AgentName.REQUEST_ORCHESTRATOR else None
            ),
        )
        agent_state.result = agent_state.result.with_recorded_tool_call(tool_call_id)


@traceable(name="Executor Node", process_inputs=compact_trace_inputs, process_outputs=compact_trace_outputs)
@persisted_operation(NodeName.EXECUTOR)
def run_executor(agent_state: AgentState) -> AgentState:
    """Run serial tools first, then concurrent-safe tools; record in plan order."""
    if agent_state.checkpoints.task_completed:
        return agent_state
    planner_state = agent_state.node_states.planner
    plan = planner_state.plan
    if plan is None or not plan.steps:
        return agent_state
    question_steps = [step for step in plan.steps if step.tool == QUESTION_TOOL_NAME]
    if question_steps:
        # Asking for user input is a durable execution boundary. Do not run
        # or record any sibling tool calls from the same planning response.
        plan = plan.model_copy(update={"steps": question_steps[:1]})
        planner_state.plan = plan
    agent_state.result = agent_state.result.copy(
        answer_status=AnswerStatus.PENDING, execution_status=ExecutionStatus.PENDING,
    )
    context = agent_state.execution_context
    tool_repo = MessageToolRepository() if isinstance(context.roundtrip_id, UUID) else None
    from common.scoped_ids import ScopedIdRepository
    scoped_id_repository = (
        ScopedIdRepository(tool_repo.connection)
        if tool_repo is not None
        else None
    )
    allowed = ToolManager().get_eligible_tool_names(agent_state)
    prior_results = _tool_results_by_local_step_id(agent_state)
    pending: list[tuple[PlanStep, dict[str, Any], str]] = []
    batch_counts: dict[str, int] = {}
    for step in plan.steps:
        args = _substitute_refs(step.args, prior_results)
        rejection = ""
        if not rejection and step.tool not in allowed:
            rejection = f"Tool '{step.tool}' is not allowed for this agent."
        elif not rejection:
            signature = build_signature({"tool_name": step.tool, "input": args})
            # Sibling and nested agents share a roundtrip, but not a run.
            count = agent_state.tool_state.request_count(signature)
            # Reserve in-flight calls as well as previously completed calls.
            in_batch = batch_counts.get(signature, 0)
            if count + in_batch >= MAX_IDENTICAL_TOOL_CALLS:
                rejection = f"Tool request for '{step.tool}' was already made in this agent run."
            else:
                batch_counts[signature] = in_batch + 1
        pending.append((step, args, rejection))

    with bind_agent_context(agent_state):
        register_default_tools()
        results: dict[int, StepExecutionResult] = {}
        concurrent_steps = []
        for index, (step, args, rejection) in enumerate(pending):
            if not rejection and GLOBAL_TOOL_REGISTRY.can_run_concurrently(step.tool):
                concurrent_steps.append((index, step, args))
            else:
                message = _tool_progress_message(step.tool)
                if message:
                    agent_state.update_progress(NodeName.EXECUTOR, message=message)
                results[index] = execute_step(
                    step, tool_results_by_step_id=prior_results, allowed_tool_names=allowed,
                    resolved_args=args, rejection_reason=rejection,
                )
        if concurrent_steps:
            labels = list(dict.fromkeys(
                message for _, step, _ in concurrent_steps
                if (message := _tool_progress_message(step.tool))
            ))
            if labels:
                agent_state.update_progress(NodeName.EXECUTOR, message="; ".join(labels))
            with ThreadPoolExecutor(max_workers=len(concurrent_steps)) as executor:
                futures = [
                    executor.submit(
                        copy_context().run, execute_step, step,
                        tool_results_by_step_id=prior_results,
                        allowed_tool_names=allowed,
                        resolved_args=args,
                    )
                    for _, step, args in concurrent_steps
                ]
                for (index, _, _), future in zip(concurrent_steps, futures):
                    results[index] = future.result()
        for index, (step, args, rejection) in enumerate(pending):
            result = results[index]
            if not rejection:
                agent_state.tool_state.record_request(
                    build_signature({"tool_name": step.tool, "input": args})
                )
            _record_step_result(
                agent_state,
                plan=plan,
                tool_repo=tool_repo,
                iteration_number=planner_state.plan_count,
                execution_result=result,
                scoped_id_repository=scoped_id_repository,
            )
        append_execution_messages(agent_state)
    if agent_state.checkpoints.task_completed:
        agent_state.node_states.planner.decision_status = DecisionStatus.SATISFIED
        agent_state.result = agent_state.result.copy(
            answer_status=AnswerStatus.SUCCESS, execution_status=ExecutionStatus.SUCCESS,
        )
    return agent_state


def _tool_progress_message(tool_name: str) -> str | None:
    try:
        tool = GLOBAL_TOOL_REGISTRY.get(tool_name)
    except UnknownToolError:
        return None
    return getattr(tool, "progress_message", None)


def _agent_completion_result(
    *,
    agent_name: str,
    state: AgentState,
    error: str | None = None,
) -> ToolResult:
    """Translate internal subagent state into the parent capability contract."""
    status = state.result.answer_status
    if state.result.execution_status not in {ExecutionStatus.PENDING, ExecutionStatus.SUCCESS}:
        status = state.result.execution_status
    outcome_status = {
        AnswerStatus.SUCCESS: ToolOutcomeStatus.COMPLETED,
        AnswerStatus.PARTIAL_SUCCESS: ToolOutcomeStatus.PARTIAL,
        ExecutionStatus.PARTIAL: ToolOutcomeStatus.PARTIAL,
        ExecutionStatus.NO_NEW_WORK: ToolOutcomeStatus.FAILED,
        AnswerStatus.FAILED: ToolOutcomeStatus.FAILED,
        AnswerStatus.PENDING: ToolOutcomeStatus.NEEDS_INPUT,
    }[status]
    missing_inputs = (
        list(state.node_states.evaluator.missing_information)
        if outcome_status != ToolOutcomeStatus.COMPLETED else []
    )
    outcome = ToolOutcome(
        status=outcome_status,
        reason=error or ("; ".join(missing_inputs) if missing_inputs else None),
        missing_inputs=missing_inputs,
    )
    tool_results = state.gather_tool_results()
    artifact_evidence_by_id: dict[str, EvidenceView] = {}
    artifacts: dict[str, AgentArtifact] = {}
    for result in tool_results:
        if result.status != "completed":
            continue
        for item in result.evidence:
            if result.tool_name == TOOL_NAME_FILE_PROMOTE or item.source == TOOL_NAME_FILE_PROMOTE:
                path = item.metadata.get("storage_path")
                if path:
                    artifact_id = str(item.metadata.get("file_id") or item.data.get("item_id") or item.id)
                    urls = item.data.get("urls", [])
                    url = next(
                        (
                            entry.get("url") for entry in urls
                            if isinstance(entry, dict) and isinstance(entry.get("url"), str) and entry["url"].strip()
                        ),
                        None,
                    )
                    artifacts[artifact_id] = AgentArtifact(
                        artifact_id=artifact_id,
                        name=str(item.metadata.get("filename") or item.data.get("title") or PurePosixPath(path).name),
                        mime_type=item.metadata.get("mime_type"),
                        url=url,
                    )
                    artifact_evidence_by_id[item.id] = item
    evidence = list(artifact_evidence_by_id.values())
    return ToolResult(
        tool_name=agent_name,
        result=AgentToolResult(
            checkpoints=state.checkpoints.render(),
            relevant_evidence=state.checkpoints.relevant_evidence,
            scratchpad=state.scratchpad,
            artifacts=list(artifacts.values()),
        ).model_dump(mode=JSON_MODE),
        evidence=evidence,
        state=outcome,
    )
