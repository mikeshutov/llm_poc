from __future__ import annotations

import importlib
import re
from types import SimpleNamespace
from uuid import uuid4

import pytest

from integrations.web_fetch.client import WebFetchClient, WebFetchError
from capabilities.tools.web.web_fetch import web_fetch
from capabilities.tools.workspace.files import _matching_paragraphs


@pytest.mark.parametrize("content_type", ["application/pdf", "application/octet-stream"])
def test_pdf_fetch_returns_extracted_bounded_text(http_response_factory, pdf_bytes_factory, monkeypatch, content_type):
    response = http_response_factory(
        headers={"content-type": content_type}, raw_bytes=pdf_bytes_factory("Gold production report", "Silver report"),
    )
    monkeypatch.setattr("integrations.web_fetch.client.requests.get", lambda *args, **kwargs: response)

    page = WebFetchClient(max_text_chars=15, max_pdf_pages=1).fetch("https://example.com/report.pdf")

    assert page.text == "Gold production"
    assert page.content_type == "application/pdf"
    assert "%PDF" not in page.text


@pytest.mark.parametrize("raw, content_type, error", [
    (b"broken", "application/pdf", "Unable to extract"),
    (b"binary", "application/zip", "Unsupported document"),
])
def test_fetch_rejects_unreadable_binary_content(http_response_factory, monkeypatch, raw, content_type, error):
    response = http_response_factory(headers={"content-type": content_type}, raw_bytes=raw)
    monkeypatch.setattr("integrations.web_fetch.client.requests.get", lambda *args, **kwargs: response)
    with pytest.raises(WebFetchError, match=error):
        WebFetchClient().fetch("https://example.com/document")


def test_pdf_fetch_checks_size_and_empty_text(http_response_factory, pdf_bytes_factory, monkeypatch):
    response = http_response_factory(headers={"content-type": "application/pdf"}, raw_bytes=pdf_bytes_factory(""))
    monkeypatch.setattr("integrations.web_fetch.client.requests.get", lambda *args, **kwargs: response)
    with pytest.raises(WebFetchError, match="download size"):
        WebFetchClient(max_pdf_bytes=1).fetch("https://example.com/report.pdf")
    with pytest.raises(WebFetchError, match="no extractable text"):
        WebFetchClient().fetch("https://example.com/report.pdf")


def test_web_fetch_client_extracts_page_details(http_response_factory, monkeypatch) -> None:
    response = http_response_factory(
        url="https://example.com/article",
        status_code=200,
        headers={"content-type": "text/html; charset=utf-8"},
        text="""
            <html><head><title>Example Article</title>
            <meta name="description" content="An article summary."></head>
            <body><script>ignore me</script><h1>Headline</h1><p>Readable <a href="/report">report</a>.</p></body></html>
        """,
    )
    monkeypatch.setattr("integrations.web_fetch.client.requests.get", lambda *args, **kwargs: response)

    page = WebFetchClient().fetch("https://example.com/article")

    assert page.title == "Example Article"
    assert page.description == "An article summary."
    assert page.text == "Example Article\n\nHeadline\n\nReadable [report](https://example.com/report)."
    assert page.headings == ()
    assert dict(page.meta_tags) == {}
    assert "ignore me" not in page.text


def test_web_fetch_returns_typed_tool_result(monkeypatch) -> None:
    web_fetch_module = importlib.import_module("capabilities.tools.web.web_fetch")
    monkeypatch.setattr(
        web_fetch_module._client,
        "fetch",
        lambda _: SimpleNamespace(
            url="https://example.com/article",
            title="Example Article",
            description="An article summary.",
            text="Readable content.",
        ),
    )
    file_id = uuid4()
    monkeypatch.setattr(
        web_fetch_module,
        "_store_page",
        lambda page: (
            SimpleNamespace(id=file_id, name="example-article.md"),
            {
                "source_url": page.url,
                "title": page.title,
                "description": page.description,
                "content_type": "text/html",
                "line_count": 4,
                "token_count": 12,
                "headings": [],
                "meta_tags": {},
            },
        ),
    )

    result = web_fetch.invoke({"url": "https://example.com/article"})

    assert result.result["evidence_id"] == str(file_id)
    assert result.result["file_name"] == "example-article.md"
    assert result.result["summary"] == (
        "Fetched Example Article and saved it as example-article.md. "
        "The page details are available in the file metadata; use file_search to find text in the file."
    )
    assert result.evidence[0].summary == result.result["summary"]
    assert result.evidence[0].source == "web_fetch"
    assert result.evidence[0].type == "web_page"
    assert result.evidence[0].id == str(file_id)
    assert result.evidence[0].data["urls"][0]["url"] == "https://example.com/article"


def test_file_search_returns_complete_matching_paragraphs() -> None:
    matches = _matching_paragraphs(
        "First paragraph.\nStill first.\n\nSecond paragraph with silver.\n\nThird paragraph.",
        re.compile("silver", re.IGNORECASE),
    )

    assert matches == [{
        "text": "Second paragraph with silver.",
        "start_line": 4,
        "end_line": 4,
    }]


