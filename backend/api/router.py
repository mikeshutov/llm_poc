"""Central registration point for the versioned API domains."""

from fastapi import APIRouter

from api.domains.agents.router import router as agents_router
from api.domains.auth.router import router as auth_router
from api.domains.conversations.router import router as conversations_router
from api.domains.evidence.router import router as evidence_router
from api.domains.files.router import router as files_router
from api.domains.identity.router import router as identity_router
from api.domains.jobs.router import router as jobs_router
from api.domains.memories.router import router as memories_router
from api.domains.system.router import router as system_router
from api.domains.turns.router import router as turns_router
from api.domains.workspace.router import router as workspace_router


router = APIRouter()
for domain_router in (
    system_router,
    auth_router,
    identity_router,
    jobs_router,
    conversations_router,
    evidence_router,
    turns_router,
    files_router,
    agents_router,
    memories_router,
    workspace_router,
):
    router.include_router(domain_router)
