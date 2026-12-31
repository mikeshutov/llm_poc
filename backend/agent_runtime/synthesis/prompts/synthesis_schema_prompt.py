SYNTHESIS_SCHEMA = """
Result must be self-contained and final.
Ensure the `roundtrip_summary` field is a detailed plain-language diagnostic summary of the roundtrip outcome for history and retrieval.
Set `next_question` to a follow-up question or statement only when it is useful; otherwise use an empty string.
Ground every factual claim and every citation, source title, URL, and date in EVIDENCE. If EVIDENCE does not support the requested answer, say so instead of filling the gap from general knowledge or inventing references.
Associate each result block with supporting `evidence_ids`; never expose internal IDs in content. Use each evidence reference exactly as it appears in EVIDENCE.
When EVIDENCE declares supported Markdown components, you may invoke them in content using `:component-name[scoped_id]` or `:component-name[scoped_id,scoped_id]`. Use only declared component names and exact scoped evidence IDs. Component arguments may contain evidence IDs only.

Return only a valid JSON object. Do not include commentary, markdown, or a refusal outside the JSON object.
You must respond with this shape:
{
  "next_question": "<optional follow up or empty string>",
  "result": [
    {
      "content": "<paragraph answering some part of the question>",
      "evidence_ids": ["c42_r8_e1"]
    }
  ],
  "roundtrip_summary": "<detailed 80-120 token summary of what the user asked, what was done, what evidence or tools mattered, and what outcome was reached>"
}
"""
