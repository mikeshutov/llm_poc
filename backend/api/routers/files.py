from typing import Annotated
from http import HTTPStatus
from uuid import UUID
from fastapi import APIRouter, Depends, File, UploadFile, Query
from fastapi.responses import FileResponse
from api.dependencies import get_current_user_id
from api.schemas.common import Page, PaginationParams
from api.schemas.domains import Asset
from api.common.exceptions import not_implemented

router = APIRouter(prefix="/api/v1/files", tags=["Files"], dependencies=[Depends(get_current_user_id)])

def pagination(limit: int = Query(10, ge=1, le=100), before: str | None = None, after: str | None = None) -> PaginationParams:
    return PaginationParams(limit=limit, before=before, after=after)

@router.get("", response_model=Page[Asset], summary="List user files", description="Lists files owned by the authenticated user with cursor pagination.")
def list_files(page: Annotated[PaginationParams, Depends(pagination)]) -> None:
    not_implemented("File listing")

@router.post("", response_model=Asset, status_code=HTTPStatus.CREATED, summary="Upload a file", description="Uploads a file owned by the authenticated user and returns its asset ID.")
def upload_file(file: UploadFile = File(...)) -> None:
    not_implemented("File upload")

@router.get("/{asset_id}/content", response_class=FileResponse, summary="Download file content")
def download_file(asset_id: UUID) -> None:
    not_implemented("File download")

@router.get("/{asset_id}", response_model=Asset, summary="Get file metadata/status")
def get_file(asset_id: UUID) -> None:
    not_implemented("File metadata")

@router.delete("/{asset_id}", status_code=HTTPStatus.NO_CONTENT, summary="Delete file")
def delete_file(asset_id: UUID) -> None:
    not_implemented("File deletion")
