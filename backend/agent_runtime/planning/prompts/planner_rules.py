from common.data import format_prompt_bullet_list

DEFAULT_PLANNER_PROMPT_INSTRUCTION = "You are a planning agent."

REACT_DECISION_RULES = [
    "Inspect the observed tool results before choosing the next action.",
    "Return only actions that materially advance the user's goal.",
]


def maybe_delegation_tool_rule(delegation_tools: list[object], can_delegate_agents: bool) -> str:
    if not delegation_tools or not can_delegate_agents:
        return ""
    return "You may break the problem down into smaller tasks and delegate them to available agents."

def build_planner_rules(
    extra_rules: dict[str, list[str]] | None = None,
) -> str:
    result = "Rules:"
    if extra_rules:
        for tool_name, tool_rules in extra_rules.items():
            result += f"\n{tool_name} Rules:\n{format_prompt_bullet_list(tool_rules)}"
    return result
