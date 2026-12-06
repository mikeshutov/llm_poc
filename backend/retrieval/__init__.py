from retrieval.reranker_models import (
    Candidate,
    RerankerRequest,
    RerankerRequestCandidate,
    RerankerResponse,
    RerankerScore,
)
from retrieval.reranker_constants import DEFAULT_TOP_K

__all__ = [
    "Candidate",
    "CandidateReranker",
    "DEFAULT_TOP_K",
    "RerankerRequest",
    "RerankerRequestCandidate",
    "RerankerResponse",
    "RerankerScore",
    "RerankerClient",
    "RerankerUnavailableError",
    "build_reranker_query",
    "rerank_candidates",
]


def __getattr__(name: str):
    """Load runtime reranking only when the application requests it.

    Lightweight services such as the reranker HTTP server need the shared
    request models but do not need the application-side reranking orchestration
    (or its database/logging dependencies) during startup.
    """
    if name in {"CandidateReranker", "build_reranker_query", "rerank_candidates"}:
        from retrieval.reranker import CandidateReranker, build_reranker_query, rerank_candidates

        return {
            "CandidateReranker": CandidateReranker,
            "build_reranker_query": build_reranker_query,
            "rerank_candidates": rerank_candidates,
        }[name]
    if name in {"RerankerClient", "RerankerUnavailableError"}:
        from serviceclients.reranker import RerankerClient, RerankerUnavailableError

        return {
            "RerankerClient": RerankerClient,
            "RerankerUnavailableError": RerankerUnavailableError,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
