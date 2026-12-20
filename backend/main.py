"""API and optional single-origin production frontend. Start from the repository root."""
from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .library import DATA, LAWS
from .search_engine import SearchEngine

BUILD = Path(__file__).resolve().parents[1] / "frontend" / "build"


def initialize(app):
    if hasattr(app.state, "engine"):
        return
    mode = os.getenv("MINELAW_MODE", "hybrid")
    client = None
    if mode == "hybrid":
        from .custom_client import CustomClient
        client = CustomClient()
    elif mode != "lexical":
        raise ValueError("MINELAW_MODE must be hybrid or lexical")
    app.state.engine = SearchEngine(client)
    app.state.mode = mode


@asynccontextmanager
async def lifespan(app):
    initialize(app)
    yield


app = FastAPI(title="MineLawHub API", version="2.0.0", lifespan=lifespan)
origins = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
app.add_middleware(CORSMiddleware, allow_origins=[s.strip() for s in origins if s.strip()],
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type", "Range"])
router = APIRouter()


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=600)
    law_id: str | None = None

    @field_validator("law_id")
    @classmethod
    def known_law(cls, value):
        if value is not None and value not in LAWS:
            raise ValueError("Unknown law")
        return value


class SearchRequest(ChatRequest):
    top_k: int = Field(default=5, ge=1, le=10)


@router.get("/health")
def health(request: Request):
    return {"status": "healthy", "service": app.title, "version": app.version,
            "mode": request.app.state.mode}


@router.get("/stats")
def stats(request: Request):
    return {"status": "operational", "mode": request.app.state.mode,
            "database": {"total_documents": len(request.app.state.engine.entries),
                         "laws": len(LAWS), "collection_name": "mining_law_docs", "status": "ready"}}


@router.post("/chat")
def chat(body: ChatRequest, request: Request):
    return request.app.state.engine.chat(body.query, body.law_id)


@router.post("/embed-search")
def search(body: SearchRequest, request: Request):
    matches = request.app.state.engine.search(body.query, body.top_k, body.law_id)
    return {"results": matches, "total": len(matches)}


@router.get("/laws/{law_id}/pdf")
def pdf(law_id: str):
    if law_id not in LAWS:
        raise HTTPException(404, "Unknown law")
    path = DATA / "pdfs" / (LAWS[law_id]["file"] + ".pdf")
    return FileResponse(path, media_type="application/pdf", filename=path.name,
                        content_disposition_type="inline")


@router.get("/laws/{law_id}/provisions")
def provisions(law_id: str, request: Request):
    if law_id not in LAWS:
        raise HTTPException(404, "Unknown law")
    return [dict(**p.metadata(), text=p.text)
            for p in request.app.state.engine.entries if p.law_id == law_id]


# Keep the original API endpoints for external clients.
app.include_router(router, prefix="/api")
app.include_router(router, include_in_schema=False)


@app.get("/api")
def root():
    return {"status": "online", "message": "Welcome to MineLawHub API", "docs": "/docs"}


if (BUILD / "index.html").is_file():
    app.mount("/assets", StaticFiles(directory=BUILD / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    @app.get("/chat", include_in_schema=False)
    @app.get("/about", include_in_schema=False)
    @app.get("/laws", include_in_schema=False)
    @app.get("/laws/{law_id}", include_in_schema=False)
    def frontend():
        return FileResponse(BUILD / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/{filename}", include_in_schema=False)
    def asset(filename: str):
        if filename not in {"quarry.webp", "illustrations.webp", "mark.svg"}:
            raise HTTPException(404)
        return FileResponse(BUILD / filename)
else:
    app.get("/", include_in_schema=False)(root)
