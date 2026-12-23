import pytest

from capabilities.tools.workspace import files as workspace_files


@pytest.mark.parametrize(
    ("file_name", "content"),
    [
        ("report.html", "<html>\n  <body>Report</body>\n</html>\n"),
        ("notes.md", "# Notes\n\nThe report is ready.\n"),
        ("script.py", "def answer():\n    return 42\n"),
        ("data.json", '{"status": "ready", "count": 2}\n'),
    ],
)
def test_file_read_returns_complete_utf8_content_for_text_formats(
    tmp_path,
    monkeypatch,
    file_name,
    content,
):
    target = tmp_path / file_name
    target.write_text(content, encoding="utf-8")
    monkeypatch.setattr(workspace_files, "_workspace_root", lambda: tmp_path)
    monkeypatch.setattr(workspace_files, "_safe_file_name", lambda _file_name: target)

    result = workspace_files.file_read.invoke({"file_name": file_name})

    assert result.result["operation"] == "read"
    assert result.result["content"] == content
    assert "matches" not in result.result


def test_file_read_returns_content_and_matching_paragraphs_with_options(tmp_path, monkeypatch):
    content = "<h1>Overview</h1>\n\nRevenue increased.\n\nCosts decreased.\n"
    target = tmp_path / "report.html"
    target.write_text(content, encoding="utf-8")
    monkeypatch.setattr(workspace_files, "_workspace_root", lambda: tmp_path)
    monkeypatch.setattr(workspace_files, "_safe_file_name", lambda _file_name: target)

    result = workspace_files.file_read.invoke(
        {
            "file_name": "report.html",
            "options": {"regex": "revenue", "start_line": 3, "end_line": 3},
        }
    )

    assert result.result["content"] == "Revenue increased.\n"
    assert result.result["regex"] == "revenue"
    assert result.result["matches"] == [
        {"text": "Revenue increased.", "start_line": 3, "end_line": 3}
    ]
