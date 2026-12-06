"""The standalone evaluator must not require the application HTTP client."""

import subprocess
import sys


def test_evaluator_models_import_without_requests():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['requests'] = None; "
            "from serviceclients.completion_evaluator.models import CompletionEvaluatorResult; "
            "print(CompletionEvaluatorResult(entailment=1, contradiction=0, neutral=0))",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "entailment=1.0" in result.stdout
