from capabilities.discovery.models import AvailableSkill, CapabilityDiscoveryResult
from capabilities.registry.models import SkillDefinition
from capabilities.skills.catalog import SKILL_CATALOG
from agent_runtime.models.agent_profile import AgentProfile
from agent_runtime.models.agent_state import AgentState
from agent_runtime.models.agent_prompt import AgentPrompt, PromptSectionKeys


def test_skill_definition_builds_embedding_text_from_prompt_guidance() -> None:
    definition = SkillDefinition(
        name="source_grounding",
        description="Ground factual answers in retrieved sources.",
        instructions="Cite the relevant evidence for each material claim.",
    )

    assert definition.embedding_text == (
        "source_grounding\n"
        "Ground factual answers in retrieved sources.\n"
        "Cite the relevant evidence for each material claim."
    )


def test_discovered_skills_are_prompt_guidance_only() -> None:
    prompt = AgentPrompt(
        instruction="Complete the task.",
        skills=[AvailableSkill(
            name="source_grounding",
            description="Use retrieved sources.",
            instructions="Cite evidence for material claims.",
        )],
    )
    prompt.include_section(PromptSectionKeys.SKILLS)

    raw = prompt.sections_raw[PromptSectionKeys.SKILLS]
    assert raw.startswith("## Matched skills")
    assert "### source_grounding" in raw
    assert "Cite evidence for material claims." in raw
    assert "do not grant tools" in raw


def test_agent_state_places_matched_skills_under_objective() -> None:
    state = AgentState.new(
        agent_profile=AgentProfile(name="test_agent", scope="test"),
        task="Research silver demand",
        llm=object(),
    )
    state.inputs.discovered_capabilities = CapabilityDiscoveryResult(
        skills=[AvailableSkill(
            name="evidence_grounded_research",
            description="Use retrieved evidence.",
            instructions="Cite material claims.",
        )],
    )

    rendered = state.render_agent_state_prompt()

    assert rendered.index("## Objective") < rendered.index("## Matched skills")
    assert rendered.index("## Matched skills") < rendered.index("## Working memory")


def test_empty_skill_catalog_does_not_add_prompt_section() -> None:
    prompt = AgentPrompt(instruction="Complete the task.")
    prompt.include_section(PromptSectionKeys.SKILLS)

    assert PromptSectionKeys.SKILLS not in prompt.sections_raw


def test_agent_state_is_emitted_as_markdown_instead_of_json() -> None:
    prompt = AgentPrompt(
        instruction="Complete the task.",
        agent_state="## Objective\nFind relevant results.\n\n## Scratchpad\nKeep source IDs.",
    )
    prompt.include_section(PromptSectionKeys.AGENT_STATE)

    built = prompt.build()
    assert "# AGENT STATE\n\n## Objective" in built
    assert '\\n' not in built
    assert '"agent_state"' not in built


def test_capability_result_defaults_to_no_skills() -> None:
    result = CapabilityDiscoveryResult()

    assert result.skills == []


def test_baseline_skill_catalog_contains_curated_prompt_guidance() -> None:
    names = {skill.name for skill in SKILL_CATALOG}

    assert names == {
        "evidence_grounded_research",
        "web_research_synthesis",
        "workspace_artifact_creation",
        "coding_and_data_validation",
    }
    assert all(skill.instructions for skill in SKILL_CATALOG)
