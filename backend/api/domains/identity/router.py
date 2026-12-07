from typing import Annotated
from fastapi import APIRouter, Depends
from api.dependencies import get_current_user_id
from api.domains.identity.schemas import UserProfile, UserProfileUpdate
from personalization.profile.repository.repo_factory import get_user_profile_repo
from conversation.repository.repo_factory import get_conversation_repo

router = APIRouter(prefix="/api/v1/me", tags=["Identity"], dependencies=[Depends(get_current_user_id)])

@router.get("", response_model=UserProfile, summary="Resolve authenticated user", description="Returns the profile owned by the bearer token subject.")
def get_me(user_id: Annotated[str, Depends(get_current_user_id)]) -> UserProfile:
    profile = get_user_profile_repo().get_profile(user_id)
    if profile is None:
        profile = get_user_profile_repo().ensure_profile(user_id)
    return UserProfile(
        user_id=profile.user_id or user_id,
        conversation_count=get_conversation_repo().count_conversations(user_id),
        display_name=profile.display_name,
        first_name=profile.first_name,
        last_name=profile.last_name,
        preferences=profile.metadata,
        tone=profile.tone,
        default_model_provider=profile.default_model_provider,
        default_model=profile.default_model,
    )

@router.patch("", response_model=UserProfile, summary="Update user profile", description="Updates only the authenticated user's profile.")
def patch_me(request: UserProfileUpdate, user_id: Annotated[str, Depends(get_current_user_id)]) -> UserProfile:
    existing = get_user_profile_repo().get_profile(user_id)
    profile = get_user_profile_repo().update_profile(
        user_id,
        first_name=request.first_name,
        last_name=request.last_name,
        display_name=request.display_name,
        default_model_provider=(
            request.default_model_provider
            if "default_model_provider" in request.model_fields_set
            else (existing.default_model_provider if existing else None)
        ),
        default_model=(
            request.default_model
            if "default_model" in request.model_fields_set
            else (existing.default_model if existing else None)
        ),
    )
    if profile is None:
        profile = get_user_profile_repo().ensure_profile(
            user_id,
            default_model_provider=request.default_model_provider,
            default_model=request.default_model,
        )
    return UserProfile(
        user_id=profile.user_id or user_id,
        conversation_count=get_conversation_repo().count_conversations(user_id),
        display_name=profile.display_name,
        first_name=profile.first_name,
        last_name=profile.last_name,
        preferences=request.preferences if request.preferences is not None else profile.metadata,
        tone=profile.tone,
        default_model_provider=profile.default_model_provider,
        default_model=profile.default_model,
    )
