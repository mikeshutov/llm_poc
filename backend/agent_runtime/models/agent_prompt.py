from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from common.config import ROLE_ASSISTANT, ROLE_TOOL, ROLE_USER, UTF8_ENCODING
from common.data import bounded_json_value, is_meaningful_prompt_value, prune_empty_prompt_values
from common.tokenization import count_tokens
from personalization.profile.models import UserProfile
from conversation.models.context import ConversationContext
from conversation.models.messages import ConversationMessageKind
from retrieval.evidence import EvidenceView
from capabilities.discovery.models import AvailableSkill, AvailableTool
from agent_runtime.evidence_refs import project_evidence_refs
from agent_runtime.models.agent_question import AgentQuestionAnswer


def _render_matched_skills(
    skills: list[AvailableSkill],
    *,
    heading: str = "# MATCHED SKILLS",
) -> str:
    if not skills:
        return ""
    skill_template = (Path(__file__).parent / "templates" / "skill.md").read_text(
        encoding=UTF8_ENCODING
    )
    skill_sections = [
        heading,
        "Use the provided skills as guidance for solving the task at hand.",
    ]
    for skill in skills:
        skill_sections.append(skill_template.format(
            name=skill.name,
            instructions=skill.instructions or "",
        ).strip())
    return "\n\n".join(skill_sections)


def build_agent_state_prompt(state: Any) -> str:
    templates_dir = Path(__file__).parent / "templates"
    template = (templates_dir / "scratchpad.md").read_text(encoding=UTF8_ENCODING)
    skills = (
        state.inputs.discovered_capabilities.skills
        if state.inputs.discovered_capabilities is not None
        else []
    )
    return template.format(
        objective=state.inputs.task,
        skills_section=_render_matched_skills(skills, heading="## Matched skills"),
        working_memory=state.checkpoints.render() or "",
        scratchpad=state.scratchpad or "",
    )


def _render_agent_state_section(agent_state: object) -> str:
    return "# AGENT STATE\n" + str(agent_state).strip()

MESSAGE_TYPES_BY_ROLE = {
    ROLE_USER: HumanMessage,
    ROLE_ASSISTANT: AIMessage,
    ROLE_TOOL: ToolMessage,
}


class EvidenceStep(BaseModel):
    type: str
    hypothesis: str = ""
    evaluation_fields: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    evidence: list[EvidenceView] = Field(default_factory=list)
    no_results: bool = False


class PromptSectionKeys:
    USER_PROFILE = "user_profile"
    CONVERSATION_CONTEXT = "conversation_context"
    AVAILABLE_TOOL_CATEGORIES = "available_tool_categories"
    AVAILABLE_TOOLS = "available_tools"
    RULES = "rules"
    EVIDENCE = "evidence"
    MISSING_INFORMATION = "missing_information"
    TASK = "task"
    SCHEMA = "schema"
    EVIDENCE_IDS = "evidence_ids"
    QUESTION_ANSWERS = "question_answers"
    AGENT_STATE = "agent_state"
    SKILLS = "skills"


BUILTIN_SECTION_KEYS = (
    PromptSectionKeys.USER_PROFILE,
    PromptSectionKeys.CONVERSATION_CONTEXT,
    PromptSectionKeys.AVAILABLE_TOOL_CATEGORIES,
    PromptSectionKeys.AVAILABLE_TOOLS,
    PromptSectionKeys.RULES,
    PromptSectionKeys.EVIDENCE,
    PromptSectionKeys.MISSING_INFORMATION,
    PromptSectionKeys.TASK,
    PromptSectionKeys.SCHEMA,
    PromptSectionKeys.EVIDENCE_IDS,
    PromptSectionKeys.QUESTION_ANSWERS,
    PromptSectionKeys.AGENT_STATE,
    PromptSectionKeys.SKILLS,
)

ROLE_RULES_SECTION_KEYS = (PromptSectionKeys.RULES,)
INPUT_SECTION_KEYS = (
    PromptSectionKeys.USER_PROFILE,
    PromptSectionKeys.CONVERSATION_CONTEXT,
    PromptSectionKeys.AVAILABLE_TOOL_CATEGORIES,
    PromptSectionKeys.AVAILABLE_TOOLS,
    PromptSectionKeys.EVIDENCE,
    PromptSectionKeys.MISSING_INFORMATION,
    PromptSectionKeys.TASK,
    PromptSectionKeys.EVIDENCE_IDS,
    PromptSectionKeys.QUESTION_ANSWERS,
    PromptSectionKeys.AGENT_STATE,
    PromptSectionKeys.SKILLS,
)
OUTPUT_CONTRACT_SECTION_KEYS = (PromptSectionKeys.SCHEMA,)

@dataclass
class AgentPrompt:
    instruction: str
    conversation_context: ConversationContext | None = None
    user_profile: UserProfile | None = None
    task: str = ""
    rules: str = ""
    schema: str = ""
    available_tool_categories: Any = ""
    available_tools: list[AvailableTool] = field(default_factory=list)
    skills: list[AvailableSkill] = field(default_factory=list)
    evidence: list[EvidenceStep] | None = None
    missing_information: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    evidence_refs: dict[str, str] | None = None
    question_answers: list[AgentQuestionAnswer] = field(default_factory=list)
    agent_state: str = ""
    _enabled_sections: dict[str, dict[str, Any]] = field(default_factory=dict, init=False, repr=False)

    def include_section(
        self,
        key: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> AgentPrompt:
        if key not in BUILTIN_SECTION_KEYS:
            raise KeyError(f"Unknown prompt section key: {key}")
        self._enabled_sections[key] = {} if metadata is None else dict(metadata)
        return self

    @property
    def sections_raw(self) -> dict[str, Any]:
        sections: dict[str, Any] = {}
        for key, metadata in self._enabled_sections.items():
            value: Any = None
            if key == PromptSectionKeys.USER_PROFILE and self.user_profile is not None:
                value = self.user_profile.to_prompt_dict(
                    include_management_fields=bool(metadata.get("include_management_fields", False)),
                    include_tone=bool(metadata.get("include_tone", False)),
                )
            elif key == PromptSectionKeys.CONVERSATION_CONTEXT and self.conversation_context is not None:
                value = self.conversation_context.model_dump(mode="json")
            elif key == PromptSectionKeys.AVAILABLE_TOOL_CATEGORIES:
                value = self._normalize_section_value(self.available_tool_categories)
            elif key == PromptSectionKeys.AVAILABLE_TOOLS:
                value = self._normalize_section_value(self.available_tools)
            elif key == PromptSectionKeys.RULES:
                value = self.rules
            elif key == PromptSectionKeys.EVIDENCE:
                value = self._serialize_evidence_steps()
            elif key == PromptSectionKeys.MISSING_INFORMATION:
                value = self.missing_information
            elif key == PromptSectionKeys.TASK:
                value = self.task
            elif key == PromptSectionKeys.EVIDENCE_IDS:
                value = self.evidence_ids
            elif key == PromptSectionKeys.QUESTION_ANSWERS:
                value = self.question_answers
            elif key == PromptSectionKeys.SCHEMA:
                value = self.schema.strip()
            elif key == PromptSectionKeys.AGENT_STATE:
                value = self.agent_state
            elif key == PromptSectionKeys.SKILLS:
                value = _render_matched_skills(self.skills)
            if is_meaningful_prompt_value(value):
                sections[key] = value
        sections = prune_empty_prompt_values(sections)
        return project_evidence_refs(sections, self.evidence_refs) if self.evidence_refs is not None else sections

    def build(self) -> str:
        raw_sections = self.sections_raw
        parts: list[str] = []
        role_rules_parts: list[str] = []
        if is_meaningful_prompt_value(self.instruction):
            role_rules_parts.append(self.instruction.rstrip())
        for key in ROLE_RULES_SECTION_KEYS:
            value = raw_sections.get(key)
            if isinstance(value, str) and is_meaningful_prompt_value(value):
                role_rules_parts.append(value)
        if role_rules_parts:
            parts.append("# ROLE / RULES")
            parts.extend(role_rules_parts)

        input_payload = {
            key: raw_sections[key]
            for key in INPUT_SECTION_KEYS
            if key in raw_sections
            and key not in {PromptSectionKeys.AGENT_STATE, PromptSectionKeys.SKILLS}
        }
        if input_payload:
            parts.extend([
                "# INPUT",
                self._serialize_json(input_payload),
            ])
        agent_state = raw_sections.get(PromptSectionKeys.AGENT_STATE)
        if isinstance(agent_state, str) and agent_state.strip():
            parts.append(_render_agent_state_section(agent_state))
        skills = raw_sections.get(PromptSectionKeys.SKILLS)
        if not agent_state and isinstance(skills, str) and skills.strip():
            parts.append(skills.strip())

        output_parts: list[str] = []
        for key in OUTPUT_CONTRACT_SECTION_KEYS:
            value = raw_sections.get(key)
            if isinstance(value, str) and value.strip():
                output_parts.append(value.strip())
        if output_parts:
            parts.append("# OUTPUT CONTRACT")
            parts.extend(output_parts)
        return "\n\n".join(part for part in parts if part)

    def build_messages(self) -> list[Any]:
        """Build a provider-neutral chat message list for model invocation.

        The system message contains the orchestration instructions and all
        non-conversational context. Prior visible conversation messages are
        preserved as native user/assistant messages, followed by the current
        task as the final user message.
        """
        raw_sections = self.sections_raw
        system_parts: list[str] = []
        if is_meaningful_prompt_value(self.instruction):
            system_parts.append(self.instruction.strip())
        rules = raw_sections.get(PromptSectionKeys.RULES)
        if isinstance(rules, str) and rules.strip():
            system_parts.append(rules.strip())

        # Conversation history is represented by the native message list
        # below. Keep rolling summaries in the system message because they
        # are context supplied by the application, not user-authored turns.
        # Derived roundtrip projections and follow-up fields are duplicates
        # of the native message stream.
        context_sections: dict[str, Any] = {}
        summary_sections: dict[str, Any] = {}
        conversation_section = raw_sections.get(PromptSectionKeys.CONVERSATION_CONTEXT)
        if isinstance(conversation_section, dict):
            summary_sections = {
                key: conversation_section[key]
                for key in (
                    "conversation_summary",
                    "related_evidence_ids",
                )
                if is_meaningful_prompt_value(conversation_section.get(key))
            }
            if summary_sections:
                system_parts.append(
                    "# CONVERSATION SUMMARY\n" + self._serialize_json(summary_sections)
                )
        context_sections.update({
            key: raw_sections[key]
            for key in INPUT_SECTION_KEYS
            if key in raw_sections
            and key not in {
                PromptSectionKeys.CONVERSATION_CONTEXT,
                # Current tool results are emitted as native tool messages by
                # the execution loop. Do not duplicate them as system JSON.
                PromptSectionKeys.EVIDENCE,
                # Tool definitions are supplied through bind_tools() by the
                # caller. Do not duplicate the catalog as JSON system text.
                PromptSectionKeys.AVAILABLE_TOOLS,
                PromptSectionKeys.TASK,
                PromptSectionKeys.AGENT_STATE,
                PromptSectionKeys.SKILLS,
            }
        })
        if context_sections:
            if self.user_profile is not None and PromptSectionKeys.USER_PROFILE in self._enabled_sections:
                profile_metadata = self._enabled_sections[PromptSectionKeys.USER_PROFILE]
                system_parts.append(
                    "# CONTEXT\n" + self.user_profile.to_prompt_markdown(
                        include_management_fields=bool(profile_metadata.get("include_management_fields", False)),
                        include_tone=bool(profile_metadata.get("include_tone", False)),
                    )
                )

        agent_state = raw_sections.get(PromptSectionKeys.AGENT_STATE)
        if isinstance(agent_state, str) and agent_state.strip():
            system_parts.append(_render_agent_state_section(agent_state))
        skills = raw_sections.get(PromptSectionKeys.SKILLS)
        if not agent_state and isinstance(skills, str) and skills.strip():
            system_parts.append(skills.strip())

        schema = raw_sections.get(PromptSectionKeys.SCHEMA)
        if isinstance(schema, str) and schema.strip():
            system_parts.append("# OUTPUT CONTRACT\n" + schema.strip())

        history = (
            self.conversation_context.messages
            if self.conversation_context is not None
            and PromptSectionKeys.CONVERSATION_CONTEXT in self._enabled_sections
            else []
        )
        results_by_call = {
            message.parent_message_id: message
            for message in history
            if message.kind == ConversationMessageKind.TOOL_RESULT and message.parent_message_id is not None
        }
        messages: list[Any] = []
        if system_parts:
            messages.append(SystemMessage(content="\n\n".join(system_parts)))

        for message in history:
            if message.kind == ConversationMessageKind.TOOL_CALL:
                result = results_by_call.get(message.id)
                if result is None:
                    continue
                call_id = str(message.id)
                call_args = message.payload.get("input_payload", {})
                if self.evidence_refs is not None:
                    call_args = project_evidence_refs(call_args, self.evidence_refs)
                messages.append(AIMessage(
                    content=message.content,
                    tool_calls=[{
                        "id": call_id,
                        "type": "tool_call",
                        "name": message.payload["tool_name"],
                        "args": call_args,
                    }],
                ))
                payload = result.payload
                tool_payload = {
                    "tool_name": payload.get("tool_name", ""),
                    "status": payload.get("status", ""),
                    "error_message": payload.get("error_message"),
                    "duration_ms": payload.get("duration_ms"),
                    "evidence": payload.get("evidence", []),
                    "result": bounded_json_value(payload.get("result"), max_bytes=12_000),
                    "tool_metadata": payload.get("tool_metadata", {}),
                }
                if self.evidence_refs is not None:
                    tool_payload = project_evidence_refs(tool_payload, self.evidence_refs)
                messages.append(ToolMessage(
                    content=self._serialize_json(tool_payload),
                    tool_call_id=call_id,
                    name=message.payload["tool_name"],
                ))
            elif message.visibility == "visible" and message.role in {ROLE_USER, ROLE_ASSISTANT} and message.content.strip():
                messages.append(MESSAGE_TYPES_BY_ROLE[message.role](content=message.content))

        task = raw_sections.get(PromptSectionKeys.TASK)
        if isinstance(task, str) and task.strip():
            messages.append(HumanMessage(content=task.strip()))
        return messages

    @staticmethod
    def _normalize_section_value(value: Any) -> Any:
        if isinstance(value, BaseModel):
            return prune_empty_prompt_values(value.model_dump())
        if isinstance(value, list):
            return [AgentPrompt._normalize_section_value(item) for item in value]
        if isinstance(value, tuple):
            return [AgentPrompt._normalize_section_value(item) for item in value]
        if isinstance(value, dict):
            return {
                key: AgentPrompt._normalize_section_value(item)
                for key, item in value.items()
            }
        if isinstance(value, str):
            normalized = value.strip()
            if not normalized:
                return ""
            try:
                return json.loads(normalized)
            except Exception:
                return value
        return value

    def prompt_token_count(self) -> int:
        return count_tokens(self.build())

    @staticmethod
    def _serialize_json(value: Any, default: Any = str) -> str:
        return json.dumps(value, indent=2, ensure_ascii=True, default=default)

    def _serialize_evidence_steps(self) -> list[dict[str, Any]]:
        if not self.evidence:
            return []
        serialized_steps: list[dict[str, Any]] = []
        for step in self.evidence:
            serialized_steps.append(
                prune_empty_prompt_values(
                    {
                        "type": step.type,
                        "evaluation_fields": list(step.evaluation_fields),
                        "metadata": dict(step.metadata),
                        "no_results": step.no_results,
                        "evidence": [evidence.model_dump(mode="json") for evidence in step.evidence],
                    }
                )
            )
        return prune_empty_prompt_values(serialized_steps)


