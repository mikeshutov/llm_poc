"""The standalone reranker imports independently from the web application."""

import importlib


def test_reranker_imports_as_a_standalone_service():
    module = importlib.import_module("retrieval.reranker")
    assert module.CandidateReranker is not None
