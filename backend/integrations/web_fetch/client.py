from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import re

import requests
import pdfplumber
import trafilatura


class WebFetchError(RuntimeError):
    """Raised when a web page cannot be fetched or parsed."""


@dataclass(frozen=True)
class FetchedPage:
    url: str
    title: str
    description: str
    text: str
    status_code: int
    content_type: str
    headings: tuple[str, ...] = ()
    meta_tags: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_html(
        cls,
        *,
        html: str,
        url: str,
        status_code: int,
        content_type: str,
        max_text_chars: int,
    ) -> "FetchedPage":
        try:
            extracted = trafilatura.extract(
                html,
                url=url,
                include_links=True,
                include_formatting=True,
                output_format="markdown",
                with_metadata=True,
                favor_precision=True,
            )
            extracted_metadata = trafilatura.extract_metadata(html)
        except Exception as exc:
            raise WebFetchError(f"Unable to extract readable content from {url}.") from exc

        text = _normalize_text(extracted[:max_text_chars] if extracted else "")
        if not text:
            raise WebFetchError(f"Page has no extractable text: {url}.")
        return cls(
            url=url,
            title=str(getattr(extracted_metadata, "title", "") or ""),
            description=str(getattr(extracted_metadata, "description", "") or ""),
            text=text,
            status_code=status_code,
            content_type=content_type,
        )


def _normalize_text(value: str) -> str:
    normalized: list[str] = []
    blank_pending = False
    for raw_line in value.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            blank_pending = True
            continue
        if blank_pending and normalized and normalized[-1] != "":
            normalized.append("")
        normalized.append(line)
        blank_pending = False
    return "\n".join(normalized).strip()


@dataclass
class WebFetchClient:
    timeout_s: float = 20.0
    max_text_chars: int = 30_000
    max_pdf_bytes: int = 10_000_000
    max_pdf_pages: int = 20
    user_agent: str = "POCProductSearch/1.0"

    def fetch(self, url: str) -> FetchedPage:
        normalized_url = url.strip()
        if not normalized_url:
            raise ValueError("url is required and cannot be blank.")
        if not normalized_url.startswith(("http://", "https://")):
            raise ValueError("url must start with http:// or https://.")
        try:
            response = requests.get(
                normalized_url,
                headers={"User-Agent": self.user_agent, "Accept": "text/html,application/xhtml+xml"},
                timeout=self.timeout_s,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise WebFetchError(f"Unable to fetch {normalized_url}: {exc}") from exc

        content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type == "application/pdf" or response.content.startswith(b"%PDF-"):
            if len(response.content) > self.max_pdf_bytes:
                raise WebFetchError("PDF exceeds the supported download size.")
            try:
                parts = []
                remaining = self.max_text_chars
                with pdfplumber.open(BytesIO(response.content)) as pdf:
                    for page in pdf.pages[:self.max_pdf_pages]:
                        text = _normalize_text(page.extract_text() or "")[:remaining]
                        if text:
                            parts.append(text)
                            remaining -= len(text) + 2
                        if remaining <= 0:
                            break
            except Exception as exc:
                raise WebFetchError(f"Unable to extract PDF text from {normalized_url}.") from exc
            text = "\n\n".join(parts)[:self.max_text_chars]
            if not text:
                raise WebFetchError("PDF has no extractable text; scanned documents require OCR.")
            return FetchedPage(response.url or normalized_url, "", "", text, response.status_code, "application/pdf")
        if content_type and content_type not in {"text/html", "application/xhtml+xml"}:
            if not content_type.startswith("text/"):
                raise WebFetchError(f"Unsupported document content type: {content_type}.")
            text = _normalize_text(response.text[: self.max_text_chars])
            return FetchedPage(response.url or normalized_url, "", "", text, response.status_code, content_type)

        page_url = response.url or normalized_url
        return FetchedPage.from_html(
            html=response.text,
            url=page_url,
            status_code=response.status_code,
            content_type=content_type or "text/html",
            max_text_chars=self.max_text_chars,
        )
