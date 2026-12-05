from typing import Literal

from pydantic import BaseModel, Field


class DevProfile(BaseModel):
    user_id: str
    display_name: str | None = None


class DevSessionRequest(BaseModel):
    user_id: str = Field(min_length=1)


class DevSession(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
