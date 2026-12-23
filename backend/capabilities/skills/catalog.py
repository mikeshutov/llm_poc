from capabilities.registry.models.skill import SkillDefinition

SKILL_CATALOG: tuple[SkillDefinition, ...] = (
    SkillDefinition(
        name="research_synthesis",
        description="Research a question across relevant web sources and synthesize the findings.",
        instructions=(
            "Start by breaking down research into chunks and delegate chunks whenever possible."
            "Smaller topics as well as synthesis of results from delegations are to be taken care of."
            "Focus on sources from tools, general knowledge is fine for simple data but discouraged."
            "Do not fill gaps with unsupported assumptions. Distill the results into a single file that can be used as a reference rather than multiple sources."
            "Lastly compose the answer around the users question. With references or explanations."
            "Once research is completed delegate to an evaluation and provide the sources used to make the findings."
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
        name="coding_validation",
        description="Evaluate a piece of code or artifact produced by code",
        instructions=(
            "Inspect the input shape before transforming it, make the smallest correct change, "
            "run relevant validation or tests, and summarize assumptions, outputs, and failures "
            "without claiming checks that were not performed."
            "Validate the syntax proposed for correctness poor assumptions or any mistakes."
        ),
    ),
    SkillDefinition(
        name="research_evaluation",
        description="Evaluate research results produced for validity accuracy and having sufficient data to resolve quesitons.",
        instructions=(
            "Inspect the provided research results as well as the original goal and establish a rubrick. Store and update the state with the rubrick."
            "Do not perform additional research instead focus on evaluation and suggestions/corrections as well as what should be imrpoved."
            "Provide an overall score as well as a statement if this is sufficient to answer the question or more specific data is required."
        )
    )
)
