from uuid import UUID
from http import HTTPStatus
from fastapi import APIRouter, Depends
from api.dependencies import get_current_user_id
from api.domains.workspace.schemas import WorkspaceFile, WorkspaceFileCreate, WorkspaceFileUpdate
from api.common.exceptions import not_implemented

router = APIRouter(prefix="/api/v1/workspace/files", tags=["Workspace"], dependencies=[Depends(get_current_user_id)])

@router.get("", response_model=list[WorkspaceFile], summary="List workspace files")
def list_workspace_files() -> None: not_implemented("Workspace file listing")

@router.get("/{file_id}", response_model=WorkspaceFile, summary="Read workspace file")
def get_workspace_file(file_id: UUID) -> None: not_implemented("Workspace file retrieval")

@router.post("", response_model=WorkspaceFile, status_code=HTTPStatus.CREATED, summary="Create workspace file")
def create_workspace_file(request: WorkspaceFileCreate) -> None: not_implemented("Workspace file creation")

@router.patch("/{file_id}", response_model=WorkspaceFile, summary="Edit workspace file")
def update_workspace_file(file_id: UUID, request: WorkspaceFileUpdate) -> None: not_implemented("Workspace file update")

@router.delete("/{file_id}", status_code=HTTPStatus.NO_CONTENT, summary="Delete workspace file")
def delete_workspace_file(file_id: UUID) -> None: not_implemented("Workspace file deletion")
