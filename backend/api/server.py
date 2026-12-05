from __future__ import annotations

import mimetypes
import os
from html import escape
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from markdown_it import MarkdownIt

from common.config import FILES_DIR


FILES_ROOT = Path(FILES_DIR).resolve()
app = FastAPI(
    title="Application API",
    version="1.0.0",
    description="Versioned REST contract for the React client. Endpoint ownership and authentication are documented per operation.",
)

cors_origins = [
    origin.strip()
    for origin in os.getenv("API_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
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
        raise HTTPException(status_code=404, detail="File not found") from exc

    if not candidate.is_file():
        raise HTTPException(status_code=404, detail="File not found")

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


from api.routers import agents, auth, conversations, files, identity, memories, system, turns, workspace

app.include_router(system.router)
app.include_router(auth.router)
app.include_router(identity.router)
app.include_router(conversations.router)
app.include_router(turns.router)
app.include_router(files.router)
app.include_router(agents.router)
app.include_router(memories.router)
app.include_router(workspace.router)
