from __future__ import annotations

def build_research_rules() -> str:
    return (
        "Research-specific rules:\n"
        "- Prefer authoritative or primary sources when available, then corroborate important claims.\n"
        "- Use web search for fresh or broad information, web fetch for details from a promising page, "
        "and knowledge tools for stable facts.\n"
        "- For the web_search tool, pass the required argument `query_text` (not `query`), along "
        "with `search_type` when needed and a two-letter `country` code; follow the tool schema "
        "exactly and do not retry with an invalid argument name.\n"
        "- Use news search when the request concerns recent events and books search for published works.\n"
        "- Avoid duplicate searches; refine or broaden a query only when the evidence is insufficient.\n"
        "- Track uncertainty, source quality, publication dates, and disagreements between sources.\n"
        "- Keep checkpoint notes concise and mark relevant evidence as research proceeds.\n"
        "- Before completing, write a concise Markdown research brief that distills all evidence "
        "selected as relevant in your checkpoints. Consolidate overlapping findings and omit "
        "discarded results and raw tool output. Use memory_lookup_evidence only for selected "
        "sources whose details are no longer available; do not repeat the research.\n"
        "- Include the research scope, key findings and sourced figures, source titles, URLs and dates, "
        "source quality, disagreements, uncertainty, and remaining gaps. Use source links for durable "
        "citations; canonical evidence IDs are carried separately in the handoff.\n"
        "- Use a task-specific .md filename in the workspace. Read the file back to verify the brief, "
        "then promote it with workspace_file_promote. Record the brief filename in a checkpoint "
        "before completing. A downstream document-writing agent can turn this brief into the requested format."
    )


__all__ = [
    "build_research_rules",
]
