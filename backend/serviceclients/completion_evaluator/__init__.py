from serviceclients.completion_evaluator.models import (
    CompletionEvaluatorRequest,
    CompletionEvaluatorResult,
)

__all__ = [
    "CompletionEvaluatorClient",
    "CompletionEvaluatorUnavailableError",
    "CompletionEvaluatorRequest",
    "CompletionEvaluatorResult",
]


def __getattr__(name: str):
    if name in {"CompletionEvaluatorClient", "CompletionEvaluatorUnavailableError"}:
        from serviceclients.completion_evaluator.client import (
            CompletionEvaluatorClient,
            CompletionEvaluatorUnavailableError,
        )

        return {
            "CompletionEvaluatorClient": CompletionEvaluatorClient,
            "CompletionEvaluatorUnavailableError": CompletionEvaluatorUnavailableError,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
