from __future__ import annotations

from typing import Any, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from common.html_text import html_to_plain_text
from integrations.brave import BraveSearchClient
from integrations.brave.models import NewsSearchResponse, WebSearchResponse
from integrations.brave.search_type import SearchType
from integrations.brave.web_search_params import WebSearchParams
from retrieval.evidence import EvidenceUrl, EvidenceUrlType, EvidenceView, ToolMetadata, ToolResult
from capabilities.adapters.search.candidate_mapper import (
    rerank_news_search_response,
    rerank_web_search_response,
)
from capabilities.adapters.search.constants import DEFAULT_WEB_SEARCH_CANDIDATE_LIMIT
from retrieval import DEFAULT_TOP_K
from capabilities.registry.constants import TOOL_NAME_GENERIC_WEB_SEARCH
from capabilities.registry.constants import TOOL_RESULT_TYPE_NEWS_RESULTS
from capabilities.registry.constants import TOOL_RESULT_TYPE_WEB_SEARCH_RESULTS


class GenericWebSearchArgs(BaseModel):
    query_text: str = Field(
        ...,
        min_length=1,
        description="Search query text. Use a single string and do not leave it blank.",
    )
    search_type: Literal["web_search", "suggestion_search"] = Field(
        default="web_search",
        description="Type of non-news web search to run. Use search_news for current news.",
    )
    country: str = Field(
        default="CA",
        description="Two-letter country code used for search localization.",
    )
    params: dict[str, Any] | None = Field(
        default=None,
        description="Optional provider-specific parameters.",
    )


class GenericNewsSearchMetadata(BaseModel):
    age: str | None = None


class GenericWebResultMetadata(BaseModel):
    pass


def _coerce_search_type(search_type: str) -> SearchType:
    try:
        return SearchType(search_type)
    except ValueError as exc:
        allowed = ", ".join(t.value for t in SearchType)
        raise ValueError(f"Invalid search_type '{search_type}'. Allowed values: {allowed}.") from exc


def _web_search_tool_result(result: WebSearchResponse) -> ToolResult:
    evidence: list[EvidenceView] = []
    for item in result.results:
        url = (item.url or "").strip()
        metadata = GenericWebResultMetadata()
        evidence_view = EvidenceView(
            summary=html_to_plain_text(item.description) or "Web search result.",
            source=TOOL_NAME_GENERIC_WEB_SEARCH,
        type=TOOL_RESULT_TYPE_WEB_SEARCH_RESULTS,
        metadata=metadata.model_dump(exclude_none=True),
        data={
            "item_id": url or item.title.strip(),
            "title": item.title.strip(),
            "urls": [EvidenceUrl(url=url, url_type=EvidenceUrlType.WEBSITE)] if url else [],
            "image_url": (item.image_url or "").strip(),
        })
        evidence.append(evidence_view)
    return ToolResult(
        result=result,
        tool_metadata=ToolMetadata(
            retrieved_count=result.retrieved_count,
            reranked=result.reranked,
            search_type=SearchType.WEB_SEARCH.value,
        ),

        evidence=evidence,
    )


def _news_search_tool_result(result: NewsSearchResponse) -> ToolResult:
    evidence: list[EvidenceView] = []
    for item in result.results:
        url = (item.url or "").strip()
        metadata = GenericNewsSearchMetadata(age=item.age)
        evidence_view = EvidenceView(
            summary=html_to_plain_text(item.description) or (item.age or "").strip() or "News search result.",
            source=TOOL_NAME_GENERIC_WEB_SEARCH,
        type=TOOL_RESULT_TYPE_NEWS_RESULTS,
        metadata=metadata.model_dump(exclude_none=True),
        data={
            "item_id": url or item.title.strip(),
            "title": item.title.strip(),
            "urls": [EvidenceUrl(url=url, url_type=EvidenceUrlType.WEBSITE)] if url else [],
            "image_url": (item.thumbnail_url or "").strip(),
        })
        evidence.append(evidence_view)
    return ToolResult(
        result=result,
        tool_metadata=ToolMetadata(
            retrieved_count=result.retrieved_count,
            reranked=result.reranked,
            search_type=SearchType.NEWS_SEARCH.value,
        ),

        evidence=evidence,
    )


@tool(
    TOOL_NAME_GENERIC_WEB_SEARCH,
    args_schema=GenericWebSearchArgs,
    description=(
        "Discovery tool for finding available public web pages relevant to a query. "
        "Returns page titles, URLs, and search snippets, not the full page content. "
        "Use web_fetch with a discovered URL to retrieve the page's detailed content. "
        "Use search_news for current or recent news."
    ),
)
def generic_web_search(
    query_text: str,
    search_type: str = "web_search",
    country: str = "CA",
    params: dict[str, Any] | None = None,
) -> ToolResult:
    normalized_query = query_text.strip()
    if not normalized_query:
        raise ValueError("query_text is required and cannot be blank.")
    if search_type == SearchType.NEWS_SEARCH.value:
        raise ValueError("Use search_news for news searches.")

    brave_client = BraveSearchClient()
    match _coerce_search_type(search_type):
        case SearchType.NEWS_SEARCH:
            response = brave_client.news_search(normalized_query)
            return _news_search_tool_result(rerank_news_search_response(response, goal=normalized_query, limit=DEFAULT_TOP_K))
        #case SearchType.SUGGESTION_SEARCH:
        #    return brave_client.suggest(query_text)
        case _:
            response = brave_client.web_search(
                WebSearchParams(
                    q=normalized_query,
                    country=country,
                    count=DEFAULT_WEB_SEARCH_CANDIDATE_LIMIT,
                    extra_params=params or {},
                )
            )
            return _web_search_tool_result(rerank_web_search_response(response, goal=normalized_query, limit=DEFAULT_TOP_K))




