import pytest
from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from services.api import server


def test_markdown_is_rendered_automatically(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "FILES_ROOT", tmp_path)
    (tmp_path / "brief.MD").write_text(
        "# Findings\n\n[Source](https://example.com)\n\n"
        "| Item | Count |\n| --- | --- |\n| Sources | 7 |\n\n"
        '<script>alert("unsafe")</script>\n\n[Unsafe](javascript:alert(1))',
        encoding="utf-8",
    )

    response = server.serve_file("brief.MD")

    assert isinstance(response, HTMLResponse)
    body = response.body.decode()
    assert "<h1>Findings</h1>" in body
    assert '<a href="https://example.com">Source</a>' in body
    assert "<table>" in body
    assert "<script>" not in body
    assert 'href="javascript:' not in body
    assert "default-src 'none'" in response.headers["content-security-policy"]


def test_other_files_are_served_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "FILES_ROOT", tmp_path)
    (tmp_path / "page.html").write_text("<h1>Page</h1>", encoding="utf-8")

    response = server.serve_file("page.html")

    assert isinstance(response, FileResponse)
    assert response.media_type == "text/html"


@pytest.mark.parametrize("path", ["missing.md", "../outside.md"])
def test_missing_or_outside_files_are_not_served(tmp_path, monkeypatch, path):
    monkeypatch.setattr(server, "FILES_ROOT", tmp_path)

    with pytest.raises(HTTPException) as exc:
        server.serve_file(path)

    assert exc.value.status_code == 404
