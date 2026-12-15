from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import re
from urllib.parse import urlparse

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from agent_runtime.context import current_agent_state
from assets.files.storage import scoped_file_path
from assets.models import AssetOrigin
from assets.repository.asset_repository import AssetRepository
from common.config import MARKDOWN_MIME_TYPE, UTF8_ENCODING
from common.tokenization import count_tokens
from integrations.web_fetch import WebFetchClient, WebFetchError
from retrieval.evidence import EvidenceUrl, EvidenceUrlType, EvidenceView, ToolResult
from capabilities.registry.constants import TOOL_NAME_WEB_FETCH, TOOL_RESULT_TYPE_WEB_PAGE


class WebFetchArgs(BaseModel):
    url: str = Field(..., min_length=1, description="The public HTTP or HTTPS URL to fetch.")


_client = WebFetchClient()
WEB_FETCH_FILE_NAME_TEMPLATE = "{slug}-{timestamp}.md"
WEB_FETCH_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"


def _file_name(page_url: str, title: str) -> str:
    source = title.strip() or urlparse(page_url).netloc or "web-page"
    slug = re.sub(r"[^a-z0-9]+", "-", source.casefold()).strip("-") or "web-page"
    timestamp = datetime.now(timezone.utc).strftime(WEB_FETCH_TIMESTAMP_FORMAT)
    return WEB_FETCH_FILE_NAME_TEMPLATE.format(slug=slug[:64], timestamp=timestamp)


def _store_page(page) -> tuple[object, dict[str, object]]:
    active_state = current_agent_state.get()
    user_id = active_state.execution_context.user_profile.user_id if active_state is not None else None
    file_name = _file_name(page.url, page.title)
    path = scoped_file_path(file_name, user_id=user_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_tags = dict(getattr(page, "meta_tags", ()))
    header = [
        f"# {page.title}" if page.title else "# Fetched web page",
        f"Source URL: {page.url}",
    ]
    if page.description:
        header.append(f"Description: {page.description}")
    header.extend(f"{key}: {value}" for key, value in meta_tags.items() if key != "description")
    content = "\n\n".join([*header, page.text.strip()]).strip()
    path.write_text(content, encoding=UTF8_ENCODING)
    metadata: dict[str, object] = {
        "source_url": page.url,
        "title": page.title or page.url,
        "description": page.description,
        "content_type": page.content_type,
        "line_count": len(content.splitlines()),
        "token_count": count_tokens(content),
        "headings": list(getattr(page, "headings", ())),
        "meta_tags": meta_tags,
    }
    file = AssetRepository().create_file(
        name=file_name,
        storage_path=str(path),
        mime_type=MARKDOWN_MIME_TYPE,
        user_id=user_id,
        origin=AssetOrigin.DERIVED,
        metadata=metadata,
        size_bytes=path.stat().st_size,
        checksum=sha256(content.encode(UTF8_ENCODING)).hexdigest(),
        index_content=False,
    )
    return file, metadata


@tool(
    TOOL_NAME_WEB_FETCH,
    args_schema=WebFetchArgs,
    description=(
        "Fetch a specific public web page or PDF, save it as a searchable managed Markdown file, "
        "and return file metadata. Use file_search to locate matching text or file_read to read the file. "
        "Use URLs discovered through web_search or supplied by the user. "
        "This retrieves page details; use web_search to discover available pages."
    ),
)
def web_fetch(url: str) -> ToolResult:
    try:
        page = _client.fetch(url)
    except (WebFetchError, ValueError) as exc:
        return ToolResult.error(str(exc))

    file, metadata = _store_page(page)
    file_summary = (
        f"Fetched {metadata['title']} and saved it as {file.name}. "
        "The page details are available in the file metadata; use file_search to find text in the file."
    )
    evidence = EvidenceView(
        id=str(file.id),
        summary=file_summary,
        source=TOOL_NAME_WEB_FETCH,
        type=TOOL_RESULT_TYPE_WEB_PAGE,
        data={
            "item_id": str(file.id),
            "title": str(metadata["title"]),
            "urls": [EvidenceUrl(url=page.url, url_type=EvidenceUrlType.WEBSITE)],
        },
        metadata={
            "evidence_id": str(file.id),
            "file_name": file.name,
            "description": page.description,
            **metadata,
        },
    )
    return ToolResult(
        result={
            "summary": file_summary,
            "evidence_id": str(file.id),
            "file_name": file.name,
            "description": page.description,
            **metadata,
        },
        evidence=[evidence],
    )




