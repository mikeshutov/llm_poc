"""The standalone reranker must only require its model-serving dependencies."""

import importlib
import sys


def test_reranker_models_do_not_import_http_client(monkeypatch):
    original_requests = sys.modules.get("requests")
    monkeypatch.setitem(sys.modules, "requests", None)
    try:
        module = importlib.import_module("retrieval.reranker_models")
        assert module.RerankerRequest is not None
    finally:
        if original_requests is None:
            sys.modules.pop("requests", None)
        else:
            sys.modules["requests"] = original_requests
