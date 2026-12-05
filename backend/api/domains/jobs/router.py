from fastapi import APIRouter


# Reserved for future background-job endpoints. Keeping the domain boundary in
# place avoids adding job concerns to the central router later.
router = APIRouter(prefix="/api/v1/jobs", tags=["Jobs"])
