from __future__ import annotations

from pathlib import Path

import pytest

from capabilities.adapters.writing.templates import (
    WritingTemplate,
    load_writing_template_content,
    load_writing_templates,
)


def test_load_writing_templates_validates_yaml_definitions(writing_catalog_factory, tmp_path: Path) -> None:
    writing_catalog_factory(
        """
  - id: essay
    name: Essay
    description: A structured essay.
    category: academic
    formats: [docx, pdf]
    tags: [essay, research]
    required_fields: [title, topic]
    template_file: essay.md
    version: 1
""",
        **{"essay.md": "{{ body }}"},
    )

    templates = load_writing_templates(tmp_path)

    assert templates == [
        WritingTemplate(
            id="essay",
            name="Essay",
            description="A structured essay.",
            category="academic",
            formats=["docx", "pdf"],
            tags=["essay", "research"],
            required_fields=["title", "topic"],
            template_file="essay.md",
            version=1,
        )
    ]


def test_load_writing_templates_rejects_duplicate_ids(writing_catalog_factory, tmp_path: Path) -> None:
    writing_catalog_factory(
        """
  - id: duplicate
    name: Duplicate
    description: Duplicate template.
    category: test
    formats: [md]
    tags: []
    required_fields: []
    template_file: one.md
    version: 1
  - id: duplicate
    name: Duplicate Again
    description: Duplicate template.
    category: test
    formats: [md]
    tags: []
    required_fields: []
    template_file: two.md
    version: 1
""",
        **{"one.md": "one", "two.md": "two"},
    )

    with pytest.raises(ValueError, match="Duplicate writing template id"):
        load_writing_templates(tmp_path)


def test_load_writing_templates_rejects_unsupported_formats(writing_catalog_factory, tmp_path: Path) -> None:
    writing_catalog_factory(
        """
  - id: bad
    name: Bad
    description: Bad template.
    category: test
    formats: [html]
    tags: []
    required_fields: []
    template_file: bad.md
    version: 1
""",
        **{"bad.md": "bad"},
    )

    with pytest.raises(ValueError, match="Unsupported template format"):
        load_writing_templates(tmp_path)


def test_template_body_is_loaded_only_explicitly(writing_catalog_factory, tmp_path: Path) -> None:
    writing_catalog_factory(
        """
  - id: essay
    name: Essay
    description: A structured essay.
    category: academic
    formats: [md]
    tags: [essay]
    required_fields: [title]
    template_file: essay.md
    version: 1
""",
        **{"essay.md": "private essay body"},
    )

    assert load_writing_template_content("essay", tmp_path) == "private essay body"


def test_research_paper_template_contains_required_baseline_sections() -> None:
    from capabilities.adapters.writing.templates import TEMPLATES_DIR

    definitions = {template.id: template for template in load_writing_templates(TEMPLATES_DIR)}
    research = definitions["research-paper"]
    body = load_writing_template_content("research-paper", TEMPLATES_DIR)

    assert research.required_fields == [
        "title",
        "abstract",
        "introduction",
        "methodology",
        "findings",
        "discussion",
        "limitations",
        "conclusion",
        "references",
    ]
    assert "## Abstract" in body
    assert "## 1. Introduction" in body
    assert "## 2. Methodology" in body
    assert "## 3. Findings" in body
    assert "## 4. Discussion" in body
    assert "## 5. Limitations" in body
    assert "## 6. Conclusion" in body
    assert "## References" in body
    assert "150–250-word" in body


def test_essay_template_contains_required_baseline_sections() -> None:
    from capabilities.adapters.writing.templates import TEMPLATES_DIR

    definitions = {template.id: template for template in load_writing_templates(TEMPLATES_DIR)}
    essay = definitions["essay"]
    body = load_writing_template_content("essay", TEMPLATES_DIR)

    assert essay.required_fields == [
        "title",
        "introduction",
        "body_paragraphs",
        "conclusion",
        "references",
    ]
    assert "# {{ title }}" in body
    assert "## Introduction" in body
    assert "## Body paragraphs" in body
    assert "## Conclusion" in body
    assert "## References" in body
    assert "{{ section_heading }}" not in body


