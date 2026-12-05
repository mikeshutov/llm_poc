"""The standalone reranker must not depend on Streamlit being installed."""

import importlib


def test_reranker_import_does_not_require_streamlit():
    module = importlib.import_module("retrieval.reranker")
    assert module.CandidateReranker is not None
