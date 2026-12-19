"""FastAPI entrypoint. File: app/main.py:1"""
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core import storage
from app.core.config import effective_embedding_provider, has_gemini_key, settings

logger = logging.getLogger("interview_prep")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(application: FastAPI):
    storage.init_db()
    yield
    print("Interview Prep RAG shutdown - cleanup complete")


app = FastAPI(
    title="Interview Prep RAG+MCP",
    description="RAG over own project docs (Gemini embeddings + Chroma local), MCP server exposing the retriever as tools, and a LangGraph agent consuming MCP over HTTP. FastAPI + UI + SSE.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_requests(request, call_next):
    """Observability baseline (Part 4): one structured-ish log line per request with latency."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info("%s %s -> %s %.0fms", request.method, request.url.path, response.status_code, elapsed_ms)
    return response


app.include_router(router, prefix="/api")

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_ui():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "UI not found. API at /docs"}


@app.get("/health")
async def root_health():
    return {
        "status": "ok",
        "gemini_configured": has_gemini_key(),
        "embedding_provider": effective_embedding_provider(),
        "model": settings.gemini_model,
        "mcp_url": settings.mcp_url,
    }
