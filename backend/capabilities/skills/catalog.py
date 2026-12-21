from capabilities.registry.models.skill import SkillDefinition

SKILL_CATALOG: tuple[SkillDefinition, ...] = (
    SkillDefinition(
        name="evidence_grounded_research",
        description="Produce answers grounded in retrieved evidence and source metadata.",
        instructions=(
            "Separate observed facts from interpretation. Verify material claims against the "
            "available evidence, preserve source identifiers and URLs, and state clearly when "
            "the evidence does not support a conclusion."
        ),
    ),
    SkillDefinition(
        name="web_research_synthesis",
        description="Research a question across relevant web sources and synthesize the findings.",
        instructions=(
            "Start with a focused search strategy, prefer authoritative and primary sources, "
            "compare conflicting findings, and organize the result around the user's question. "
            "Do not fill gaps with unsupported assumptions. Distill the results into a single file that can be used as a reference rather than multiple sources."
        ),
    ),
    SkillDefinition(
        name="workspace_artifact_creation",
        description="Create useful workspace files and deliverable artifacts from gathered information.",
        instructions=(
            "Choose a format appropriate to the requested deliverable, keep source details and "
            "references intact, validate the file before presenting it, and report the created "
            "artifact rather than exposing internal filesystem paths."
        ),
    ),
    SkillDefinition(
        name="coding_and_data_validation",
        description="Solve coding or structured-data tasks with validation and reproducible checks.",
        instructions=(
            "Inspect the input shape before transforming it, make the smallest correct change, "
            "run relevant validation or tests, and summarize assumptions, outputs, and failures "
            "without claiming checks that were not performed."
        ),
    ),
)
