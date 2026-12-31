from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from api.dependencies import get_current_user_id
from capabilities.registry.repository.evidence_repository import EvidenceRepository
from retrieval.evidence import EvidenceView


router = APIRouter(
    prefix="/api/v1/evidence",
    tags=["Evidence"],
    dependencies=[Depends(get_current_user_id)],
)


@router.get("", response_model=list[EvidenceView], summary="Get evidence by scoped ID")
def get_evidence(
    ids: Annotated[list[str], Query(min_length=1)],
    user_id: str = Depends(get_current_user_id),
) -> list[EvidenceView]:
    normalized_ids = list(dict.fromkeys(
        value.strip() for value in ids
        if isinstance(value, str) and value.strip()
    ))
    if not normalized_ids:
        raise HTTPException(status_code=400, detail="At least one evidence ID is required")
    if len(normalized_ids) > 100:
        raise HTTPException(status_code=400, detail="A maximum of 100 evidence IDs may be requested")

    evidence_by_id = EvidenceRepository().get_by_ids(normalized_ids, user_id=user_id)
    return [evidence_by_id[evidence_id] for evidence_id in normalized_ids if evidence_id in evidence_by_id]
