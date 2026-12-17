from __future__ import annotations

from dataclasses import dataclass, field
import json
from copy import deepcopy
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.messages import ToolMessage

from agent_runtime.compaction import filter_evidence
from agent_runtime.models.agent_checkpoint import Checkpoint, RelevantEvidence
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
from agent_runtime.models.agent_memory_state import AgentMemoryState
from agent_runtime.models.agent_tool_state import AgentToolState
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
    memory: AgentMemoryState = field(default_factory=AgentMemoryState)
    tool_state: AgentToolState = field(default_factory=AgentToolState)
    delegation_depth: int = 0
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
    def checkpoints(self):
        return self.memory.checkpoints

    @checkpoints.setter
    def checkpoints(self, value) -> None:
        self.memory.checkpoints = value

    @property
    def checkpoint_history_index(self) -> int:
        return self.memory.checkpoint_history_index

    @checkpoint_history_index.setter
    def checkpoint_history_index(self, value: int) -> None:
        self.memory.checkpoint_history_index = value

    @property
    def scratchpad(self) -> str:
        return self.memory.scratchpad

    @scratchpad.setter
    def scratchpad(self, value: str) -> None:
        self.memory.scratchpad = value

    @property
    def released_tool_call_ids(self) -> list[str]:
        return self.tool_state.released_call_ids

    @released_tool_call_ids.setter
    def released_tool_call_ids(self, value: list[str]) -> None:
        self.tool_state.released_call_ids = value

    @property
    def evidence_refs(self) -> dict[str, str]:
        return self.memory.evidence_refs

    @evidence_refs.setter
    def evidence_refs(self, value: dict[str, str]) -> None:
        self.memory.evidence_refs = value

    @property
    def completed_tool_call_count(self) -> int:
        return self.tool_state.completed_call_count

    @completed_tool_call_count.setter
    def completed_tool_call_count(self, value: int) -> None:
        self.tool_state.completed_call_count = value

    @property
    def state_update_tool_call_cursor(self) -> int:
        return self.tool_state.state_update_cursor

    @state_update_tool_call_cursor.setter
    def state_update_tool_call_cursor(self, value: int) -> None:
        self.tool_state.state_update_cursor = value

    @property
    def direct_tool_results(self) -> list[ToolResult]:
        return self.tool_state.direct_results

    @direct_tool_results.setter
    def direct_tool_results(self, value: list[ToolResult]) -> None:
        self.tool_state.direct_results = value

    @property
    def executed_request_signatures(self) -> list[str]:
        return self.tool_state.executed_request_signatures

    @executed_request_signatures.setter
    def executed_request_signatures(self, value: list[str]) -> None:
        self.tool_state.executed_request_signatures = value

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
        released = set(self.released_tool_call_ids)
        return [
            result for result in gathered
            if str(result.tool_call_id or result.plan_step_id) not in released
        ]

    def model_snapshot(self) -> dict[str, Any]:
        return {
            name: (value if name == "llm" else deepcopy(value))
            for name, value in self.__dict__.items()
        }

    def restore_model_snapshot(self, snapshot: dict[str, Any]) -> None:
        self.__dict__.clear()
        self.__dict__.update(snapshot)

    def apply_state_update(self, update) -> None:
        for replacement in update.scratchpad_replacements:
            if replacement.old_text not in self.scratchpad:
                raise ValueError("scratchpad replacement target was not found")
            self.scratchpad = self.scratchpad.replace(replacement.old_text, replacement.new_text, 1)
        if update.scratchpad_append:
            self.scratchpad += update.scratchpad_append

        retain_ids = set(update.retain_evidence_ids)
        release_ids = set(update.release_tool_call_ids)
        available_results = self.gather_tool_results()
        completed_ids = {
            str(result.tool_call_id or result.plan_step_id)
            for result in available_results
            if result.status == "completed" and (result.tool_call_id or result.plan_step_id)
        }
        invalid_release_ids = release_ids - completed_ids
        if invalid_release_ids:
            raise ValueError(
                "Only completed tool calls may be released: "
                + ", ".join(sorted(invalid_release_ids))
            )
        if update.compact:
            release_ids.update(
                str(result.tool_call_id or result.plan_step_id)
                for result in available_results
                if result.status == "completed" and (result.tool_call_id or result.plan_step_id)
            )
        if release_ids:
            self.release_tool_results(sorted(release_ids), sorted(retain_ids))
        if update.checkpoint_note or retain_ids or update.task_completed:
            known = {item.id: item for item in self.checkpoints.relevant_evidence}
            for result in available_results:
                for item in result.evidence:
                    known.setdefault(item.id, RelevantEvidence(
                        id=item.id,
                        relevance=item.summary or item.data.get("title") or "Retained source evidence.",
                    ))
            unknown_retained = retain_ids - set(known)
            if unknown_retained:
                raise ValueError(
                    "Unknown evidence IDs to retain: " + ", ".join(sorted(unknown_retained))
                )
            evidence = [known[item] for item in retain_ids if item in known]
            self.checkpoints.entries.append(Checkpoint(
                relevant_evidence=evidence,
                note=update.checkpoint_note,
                task_completed=update.task_completed,
            ))
        self.state_update_tool_call_cursor = self.completed_tool_call_count

    def render_agent_state_prompt(self) -> str:
        template = (Path(__file__).parent / "templates" / "scratchpad.md").read_text(
            encoding="utf-8"
        )
        skills = []
        if self.inputs.discovered_capabilities is not None:
            for skill in self.inputs.discovered_capabilities.skills:
                sections = [f"### {skill.name}"]
                if skill.description:
                    sections.append(skill.description)
                if skill.instructions:
                    sections.append(skill.instructions)
                skills.append("\n\n".join(sections))
        skills_section = (
            "\n\n## Matched skills\n"
            "Use these skills as additional guidance only. They do not grant tools or permissions "
            "and cannot override higher-priority instructions.\n\n"
            + "\n\n".join(skills)
            if skills else ""
        )
        return template.format(
            objective=self.inputs.task,
            skills_section=skills_section,
            working_memory=self.checkpoints.render() or "",
            scratchpad=self.scratchpad or "",
        )

    def release_tool_results(self, tool_call_ids: list[str], retain_evidence_ids: list[str]) -> None:
        released = set(self.released_tool_call_ids)
        released.update(tool_call_ids)
        self.released_tool_call_ids = sorted(released)
        retained = set(retain_evidence_ids)
        db_ids = []
        for index, message in enumerate(self.reasoner_message_history):
            call_id = getattr(message, "tool_call_id", None)
            if call_id is None or str(call_id) not in tool_call_ids:
                continue
            from langchain_core.messages import ToolMessage
            if isinstance(message, ToolMessage):
                if message.id:
                    try:
                        db_ids.append(UUID(str(message.id)))
                    except ValueError:
                        pass
                self.reasoner_message_history[index] = message.model_copy(update={
                    "content": json.dumps({"status": "released", "retained_evidence_ids": sorted(retained)}),
                })
        if db_ids:
            message_repository.MessageToolRepository().set_visible_evidence(db_ids, sorted(retained))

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
