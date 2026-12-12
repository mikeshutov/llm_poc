from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any
from uuid import UUID

from langchain_core.messages import ToolMessage

from agent_runtime.compaction import filter_evidence
from agent_runtime.models.agent_checkpoint import CheckpointState
from agent_runtime.constants import NodeName
from agent_runtime.models.agent_execution import ExecutionState, ExecutionProgress

from llm.chat_models import build_chat_model
from llm.conversation_model_config import ConversationModelConfig
from agent_runtime.models.agent_profile import AgentProfile, PromptState
from agent_runtime.models.agent_inputs import AgentInputs
from agent_runtime.models.plan import Plan
from agent_runtime.models.synthesized_result import SynthesisResult
from .agent_execution_context import AgentExecutionContext
from .agent_result import AgentResult, AnswerStatus, ExecutionStatus
from retrieval.evidence import ToolResult
from agent_runtime.models.node_state import AgentNodeStates
from capabilities.registry.repository import message_repository
from agent_runtime.persistence.repository import AgentStateRepository
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus

@dataclass
class AgentState:
    """Agent working data with separate execution bookkeeping and user progress."""

    agent_profile: AgentProfile
    inputs: AgentInputs = field(default_factory=AgentInputs)
    execution_context: AgentExecutionContext = field(default_factory=AgentExecutionContext)
    execution: ExecutionState = field(default_factory=ExecutionState)
    progress: ExecutionProgress = field(default_factory=ExecutionProgress)
    substates: dict[UUID, "AgentState"] = field(default_factory=dict)
    node_states: AgentNodeStates = field(default_factory=AgentNodeStates)
    result: AgentResult = field(default_factory=AgentResult)
    reasoner_result: SynthesisResult | None = None
    reasoner_message_history: list[Any] = field(default_factory=list)
    checkpoints: CheckpointState = field(default_factory=CheckpointState)
    checkpoint_history_index: int = 0
    direct_tool_results: list[ToolResult] = field(default_factory=list)
    executed_request_signatures: list[str] = field(default_factory=list)
    evidence_refs: dict[str, str] = field(default_factory=dict)
    llm: Any = field(
        default_factory=lambda: build_chat_model(
            provider=ConversationModelConfig.build_default().provider,
            model_name=ConversationModelConfig.build_default().model,
        ),
        repr=False,
    )

    @classmethod
    def new(
        cls,
        agent_profile: AgentProfile,
        task: str = "",
        inputs: AgentInputs | None = None,
        execution_context: AgentExecutionContext | None = None,
        llm: Any | None = None,
    ) -> "AgentState":
        resolved_execution_context = (
            AgentExecutionContext.new()
            if execution_context is None
            else execution_context
        )
        return cls(
            inputs=AgentInputs.new(task=task) if inputs is None else inputs,
            execution_context=resolved_execution_context,
            agent_profile=agent_profile,
            llm=(
                build_chat_model(
                    provider=resolved_execution_context.model_config.provider,
                    model_name=resolved_execution_context.model_config.model,
                )
                if llm is None
                else llm
            ),
        )

    def begin_plan(self, plan: Plan | None, *, needs_replan: bool = False) -> None:
        self.node_states.planner.plan = None if plan is None else plan.model_copy(deep=True)
        self.node_states.planner.needs_replan = needs_replan
        self.node_states.planner.plan_count += 1

    def save_state(self) -> None:
        """Persist only this execution; children own their revisions and snapshots."""
        AgentStateRepository().save(self)

    @classmethod
    def load_state(cls, execution_id: UUID | str) -> "AgentState":
        # Registry initialization depends on AgentState; resolve only at load time.
        from capabilities.registry.global_registry import (
            GLOBAL_TOOL_REGISTRY, register_default_tools, register_agent_tools,
        )

        register_default_tools()
        return AgentStateRepository().load(
            UUID(str(execution_id)), state_type=cls, resolve_tool=GLOBAL_TOOL_REGISTRY.get,
            register_profiles=register_agent_tools,
        )

    def update_progress(
        self,
        node: NodeName | None,
        *,
        status: AgentLifecycleStatus | None = None,
        message: str | None = None,
    ) -> None:
        if status is None and message is None:
            raise TypeError("update_progress requires status or message")
        if status is not None:
            self.execution.status = status
        self.progress.node = node
        self.progress.message = status.progress_message if message is None else message
        if self.execution.revision:
            self.save_state()

    def finish_execution(self, *, failed: bool = False) -> None:
        failed = (
            failed or self.result.answer_status == AnswerStatus.FAILED
            or self.result.execution_status == ExecutionStatus.FAILED
        )
        self.update_progress(
            None,
            status=AgentLifecycleStatus.FAILED if failed else AgentLifecycleStatus.COMPLETED,
        )

    @property
    def max_turns(self) -> int:
        return self.agent_profile.max_turns

    @property
    def iteration(self) -> int:
        """The zero-based reasoning iteration for the next prompt."""
        return self.node_states.planner.plan_count

    @property
    def prompt_state(self) -> PromptState:
        """The state-specific prompt to use for the next reasoning pass."""
        return PromptState.CONTINUATION if self.iteration > 0 else PromptState.INITIAL

    @property
    def agent_name(self) -> str:
        return self.agent_profile.name

    def resolve_agent_scope(self) -> str:
        return self.agent_profile.scope

    @property
    def can_complete(self) -> bool:
        return not self.agent_profile.uses_checkpoints or self.checkpoints.task_completed

    def filter_checkpoint_evidence(self, relevant_ids: list[str]) -> None:
        """Filter only viewed evidence since this run's last successful checkpoint."""
        visible_ids = set(relevant_ids)
        visible_refs = visible_ids | {
            reference for reference, evidence_id in self.evidence_refs.items()
            if evidence_id in visible_ids
        }
        updates = []
        result_ids = []
        reviewed_ids = set()
        owned_ids = {str(identifier) for identifier in self.result.tool_call_ids}
        for index in range(self.checkpoint_history_index, len(self.reasoner_message_history)):
            message = self.reasoner_message_history[index]
            if not isinstance(message, ToolMessage) or not isinstance(message.content, str):
                continue
            try:
                payload = json.loads(message.content)
            except (ValueError, TypeError):
                continue
            updates.append((index, message.model_copy(update={
                "content": json.dumps(filter_evidence(payload, visible_refs)),
            })))
            reviewed_ids.add(message.id)
            if message.id in owned_ids:
                result_ids.append(UUID(message.id))
        if result_ids:
            message_repository.MessageToolRepository().set_visible_evidence(result_ids, relevant_ids)
        for index, message in updates:
            self.reasoner_message_history[index] = message
        self.direct_tool_results[:] = [
            result.model_copy(update={"visible_evidence_ids": list(relevant_ids)})
            if str(result.tool_call_id or result.plan_step_id) in reviewed_ids else result
            for result in self.direct_tool_results
        ]
        self.checkpoint_history_index = len(self.reasoner_message_history)

    def gather_tool_results(self) -> list[ToolResult]:
        gathered = list(self.direct_tool_results)
        if self.result.tool_call_ids:
            gathered.extend(message_repository.MessageToolRepository().list_tool_messages(
                type=message_repository.MessageToolRepository.ListType.RESULTS,
                message_ids=self.result.tool_call_ids,
            ))
        return gathered

    def gather_tool_calls(self):
        gathered = []
        if self.result.tool_call_ids:
            gathered.extend(message_repository.MessageToolRepository().list_tool_messages(
                type=message_repository.MessageToolRepository.ListType.CALLS,
                message_ids=self.result.tool_call_ids,
            ))
        return gathered

    def gather_used_tools(self) -> list[str]:
        used_tools: list[str] = []
        seen: set[str] = set()
        for tool_result in self.gather_tool_results():
            tool_name = tool_result.tool_name.strip()
            if not tool_name or tool_name in seen:
                continue
            seen.add(tool_name)
            used_tools.append(tool_name)
        return used_tools
