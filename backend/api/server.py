from __future__ import annotations

import mimetypes
import os
import logging
from contextlib import asynccontextmanager
from http import HTTPStatus
from html import escape
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from dotenv import load_dotenv
from markdown_it import MarkdownIt

from common.config import FILES_DIR
from capabilities.registry.seeder import seed_tools
from capabilities.skills import seed_skills

load_dotenv()


FILES_ROOT = Path(FILES_DIR).resolve()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    seeded_tools = seed_tools()
    seeded_skills = seed_skills()
    logging.getLogger(__name__).info(
        "Seeded %d tools and %d system skills",
        len(seeded_tools),
        len(seeded_skills),
    )
    yield


app = FastAPI(
    title="Application API",
    version="1.0.0",
    description="Versioned REST contract for the React client. Endpoint ownership and authentication are documented per operation.",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "API_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/files/{file_path:path}")
def serve_file(file_path: str) -> Response:
    """Serve a managed file with a browser-appropriate content type."""
    candidate = (FILES_ROOT / file_path).resolve()
    try:
        candidate.relative_to(FILES_ROOT)
    except ValueError as exc:
        raise HTTPException(status_code=HTTPStatus.NOT_FOUND, detail="File not found") from exc

    if not candidate.is_file():
        raise HTTPException(status_code=HTTPStatus.NOT_FOUND, detail="File not found")

    if candidate.suffix.casefold() == ".md":
        content = candidate.read_text(encoding="utf-8-sig")
        rendered = MarkdownIt("commonmark", {"html": False}).enable("table").render(content)
        return HTMLResponse(
            "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{escape(candidate.name)}</title>"
            "<style>body{max-width:900px;margin:3rem auto;padding:0 1.5rem;"
            "font:16px/1.6 system-ui,sans-serif;overflow-wrap:anywhere}"
            "pre{overflow:auto;padding:1rem;background:#f4f4f4}"
            "img{max-width:100%}table{border-collapse:collapse}"
            "th,td{border:1px solid #ccc;padding:.4rem .7rem}</style>"
            f"</head><body><main>{rendered}</main></body></html>",
            headers={
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "default-src 'none'; img-src https: http:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
            },
        )

    media_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
    return FileResponse(
        candidate,
        media_type=media_type,
        headers={
            "Content-Disposition": f"inline; filename*=UTF-8''{quote(candidate.name)}",
            "X-Content-Type-Options": "nosniff",
        },
    )


from api.router import router as api_router

app.include_router(api_router)
