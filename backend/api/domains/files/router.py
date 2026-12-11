from http import HTTPStatus
from uuid import UUID
from pathlib import Path
from typing import Annotated
from fastapi import APIRouter, Depends, File, UploadFile, Query
from fastapi.responses import FileResponse
from api.dependencies import get_current_user_id
from api.schemas.common import Page, PaginationParams
from api.domains.files.schemas import Asset
from api.services import not_found
from assets.files.file_processor import UploadedFile, process_uploaded_file
from assets.models import AssetOrigin
from assets.repository.repo_factory import get_asset_repo

router = APIRouter(prefix="/api/v1/files", tags=["Files"], dependencies=[Depends(get_current_user_id)])

def pagination(limit: int = Query(10, ge=1, le=100), before: str | None = None, after: str | None = None) -> PaginationParams:
    return PaginationParams(limit=limit, before=before, after=after)

def _to_asset(value) -> Asset:
    return Asset(asset_id=value.id, filename=value.name, content_type=value.mime_type, size_bytes=value.size_bytes, status="ready")


@router.get("", response_model=Page[Asset], summary="List user files", description="Lists files owned by the authenticated user with cursor pagination.")
def list_files(page: Annotated[PaginationParams, Depends(pagination)], user_id: Annotated[str, Depends(get_current_user_id)]) -> Page[Asset]:
    files = get_asset_repo().list_files(user_id, limit=page.limit + 1, origin=AssetOrigin.UPLOADED)
    has_more = len(files) > page.limit
    return Page[Asset](items=[_to_asset(item) for item in files[:page.limit]], has_more=has_more)

@router.post("", response_model=Asset, status_code=HTTPStatus.CREATED, summary="Upload a file", description="Uploads a file owned by the authenticated user and returns its asset ID.")
async def upload_file(file: UploadFile = File(...), user_id: Annotated[str, Depends(get_current_user_id)] = "") -> Asset:
    filename = Path(file.filename or "upload").name
    content = await file.read()
    _, asset_id, _ = process_uploaded_file(
        UploadedFile(
            name=filename,
            type=file.content_type or "application/octet-stream",
            raw_bytes=content,
        ),
        user_id=user_id,
    )
    saved = get_asset_repo().get_file(UUID(asset_id), user_id=user_id, origin=AssetOrigin.UPLOADED)
    if saved is None:
        raise not_found("File")
    return _to_asset(saved)

@router.get("/{asset_id}/content", response_class=FileResponse, summary="Download file content")
def download_file(asset_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> FileResponse:
    asset = get_asset_repo().get_file(asset_id, user_id=user_id, origin=AssetOrigin.UPLOADED)
    if asset is None or not Path(asset.storage_path).is_file():
        raise not_found("File")
    return FileResponse(asset.storage_path, media_type=asset.mime_type, filename=asset.name)

@router.get("/{asset_id}", response_model=Asset, summary="Get file metadata/status")
def get_file(asset_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> Asset:
    asset = get_asset_repo().get_file(asset_id, user_id=user_id, origin=AssetOrigin.UPLOADED)
    if asset is None:
        raise not_found("File")
    return _to_asset(asset)

@router.delete("/{asset_id}", status_code=HTTPStatus.NO_CONTENT, summary="Delete file")
def delete_file(asset_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> None:
    asset = get_asset_repo().get_file(asset_id, user_id=user_id, origin=AssetOrigin.UPLOADED)
    if asset is None or not get_asset_repo().delete_file(asset_id, user_id=user_id, origin=AssetOrigin.UPLOADED):
        raise not_found("File")
    Path(asset.storage_path).unlink(missing_ok=True)
