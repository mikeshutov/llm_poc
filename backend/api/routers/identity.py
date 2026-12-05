from fastapi import APIRouter, Depends
from api.dependencies import get_current_user_id
from api.schemas.domains import UserProfile, UserProfileUpdate
from api.common.exceptions import not_implemented

router = APIRouter(prefix="/api/v1/me", tags=["Identity"], dependencies=[Depends(get_current_user_id)])

@router.get("", response_model=UserProfile, summary="Resolve authenticated user", description="Returns the profile owned by the bearer token subject.")
def get_me() -> None:
    not_implemented("User identity")

@router.patch("", response_model=UserProfile, summary="Update user profile", description="Updates only the authenticated user's profile.")
def patch_me(request: UserProfileUpdate) -> None:
    not_implemented("User profile update")
