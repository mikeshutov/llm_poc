from __future__ import annotations

from dataclasses import dataclass, field

from capabilities.discovery.models import CapabilityDiscoveryResult
from agent_runtime.models.agent_question import AgentQuestionAnswer


@dataclass
class AgentInputs:
    task: str = ""
    request_task: str = ""
    tool_names: list[str] = field(default_factory=list)
    tool_category_names: list[str] = field(default_factory=list)
    discovered_capabilities: CapabilityDiscoveryResult | None = None
    discovered_attribute_types: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    question_answers: list[AgentQuestionAnswer] = field(default_factory=list)

    @classmethod
    def new(
        cls,
        *,
        task: str = "",
        request_task: str | None = None,
        tool_names: list[str] | None = None,
        tool_category_names: list[str] | None = None,
        discovered_capabilities: CapabilityDiscoveryResult | None = None,
        discovered_attribute_types: list[str] | None = None,
        evidence_ids: list[str] | None = None,
        question_answers: list[AgentQuestionAnswer] | None = None,
    ) -> "AgentInputs":
        return cls(
            task=task.strip(),
            request_task=(task if request_task is None else request_task).strip(),
            tool_names=[] if tool_names is None else [
                name.strip()
                for name in tool_names
                if isinstance(name, str) and name.strip()
            ],
            tool_category_names=[] if tool_category_names is None else [
                category.strip()
                for category in tool_category_names
                if isinstance(category, str) and category.strip()
            ],
            discovered_capabilities=discovered_capabilities,
            discovered_attribute_types=[] if discovered_attribute_types is None else list(discovered_attribute_types),
            evidence_ids=list(dict.fromkeys(
                evidence_id.strip()
                for evidence_id in (evidence_ids or [])
                if isinstance(evidence_id, str) and evidence_id.strip()
            )),
            question_answers=[] if question_answers is None else list(question_answers),
        )
