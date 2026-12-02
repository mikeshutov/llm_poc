from agent_runtime.models.evaluation_result import (
    EVALUATION_STATUS_RETRYABLE,
    EVALUATION_STATUS_SATISFIED,
    EVALUATION_STATUS_PARTIAL_BUT_SUFFICIENT,
    EVALUATION_STATUS_TERMINAL,
)

EVALUATOR_SCHEMA = f"""Return a single JSON object with this shape:
{{
  "status": "{EVALUATION_STATUS_RETRYABLE}",
  "relevant_evidence": ["evidence reference shown in context supporting the decision"],
  "missing_information": [
    "the missing information to reach the goal"
  ]
}}

Status values for the "status" field:
- {EVALUATION_STATUS_SATISFIED}
- {EVALUATION_STATUS_PARTIAL_BUT_SUFFICIENT}
- {EVALUATION_STATUS_RETRYABLE}
- {EVALUATION_STATUS_TERMINAL}

Rules:
- relevant_evidence must contain only IDs present in the supplied evidence. Use an empty list when no supplied evidence is relevant.
- {EVALUATION_STATUS_SATISFIED}: evidence is enough to answer well. Leave "missing_information" empty.
- {EVALUATION_STATUS_PARTIAL_BUT_SUFFICIENT}: evidence is sufficient to provide a useful answer, but an explicitly requested part is incomplete. Do not replan; describe the limitation in "missing_information".
- {EVALUATION_STATUS_RETRYABLE}: a necessary gap prevents satisfying the stated goal. Identify only the specific information that is necessary and missing. Do not return RETRYABLE merely to improve completeness, confidence, variety, precision, or supporting detail when the existing evidence is already sufficient.
- {EVALUATION_STATUS_TERMINAL}: a necessary gap exists, but continued work is unlikely to resolve it. Use "missing_information" only if it helps explain the limitation or failure.
"""
