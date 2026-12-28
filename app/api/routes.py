"""FastAPI routes: ask (RAG) + chat (agent over MCP) + ingest + sources + history."""

import asyncio
import json
from typing import Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from app.agents import runner
from app.agents.mcp_client import get_mcp_tools
from app.core import rag, storage
from app.core.config import effective_embedding_provider, has_gemini_key, settings
from app.models.schemas import (
    AskRequest,
    AskResponse,
    ChatResponse,
    Citation,
    HealthResponse,
)

router = APIRouter()


def _persist(question: str, result: Dict) -> dict:
    citations = [
        Citation(source=h["source"], text=h["text"][:500], score=h.get("score"))
        for h in rag.dedupe_hits(result.get("citations", []))
    ]
    saved_id = storage.save_question(
        question, result["answer"], [c.model_dump() for c in citations]
    )
    return storage.get_by_id(saved_id)


def _to_citations(saved_citations: list) -> List[Citation]:
    return [Citation(**c) for c in saved_citations]


@router.get("/health", response_model=HealthResponse)
async def health():
    indexed = await asyncio.to_thread(rag.count_documents)
    mcp_connected, mcp_tools = False, 0
    try:
        tools = await asyncio.wait_for(get_mcp_tools(), timeout=2)
        mcp_connected, mcp_tools = True, len(tools)
    except Exception:
        pass  # MCP server down is a normal state (direct RAG still works); report, don't fail.
    return HealthResponse(
        status="ok",
        gemini_configured=has_gemini_key(),
        embedding_provider=effective_embedding_provider(),
        model=settings.gemini_model,
        documents_indexed=indexed,
        mcp_connected=mcp_connected,
        mcp_tools=mcp_tools,
        mcp_url=settings.mcp_url,
    )


@router.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    """Part 1 path: direct RAG (search + grounded answer), no agent/MCP."""
    question = req.question.strip()
    result = await asyncio.to_thread(
        rag.answer_question, question, req.top_k, req.source, req.project
    )
    saved = _persist(question, result)
    return AskResponse(
        id=saved["id"],
        question=saved["question"],
        answer=saved["answer"],
        citations=_to_citations(saved["citations"]),
        mock_mode=result["mock_mode"],
        created_at=saved["created_at"],
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(req: AskRequest):
    """Part 3 path: LangGraph agent using MCP tools (falls back to direct RAG, mode says which)."""
    question = req.question.strip()
    result = await runner.run_chat(
        question, top_k=req.top_k, source=req.source, project=req.project
    )
    saved = _persist(question, result)
    return ChatResponse(
        id=saved["id"],
        question=saved["question"],
        answer=saved["answer"],
        citations=_to_citations(saved["citations"]),
        mock_mode=result.get("mock_mode", False),
        created_at=saved["created_at"],
        mode=result.get("mode", "rag-fallback"),
        agent_error=result.get("agent_error"),
    )


@router.get("/chat/stream")
async def chat_stream(
    q: str = Query(..., min_length=3, max_length=1000),
    top_k: int = Query(4, ge=1, le=10),
    source: Optional[str] = None,
    project: Optional[str] = None,
):
    """SSE: token/tool/status events, then one final event (persisted to history)."""

    async def gen():
        try:
            async for event in runner.stream_chat(
                q.strip(), top_k=top_k, source=source, project=project
            ):
                if event["type"] != "final":
                    yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
                    continue
                result = event["result"]
                saved = _persist(q.strip(), result)
                yield (
                    "data: "
                    + json.dumps(
                        {
                            "type": "final",
                            "id": saved["id"],
                            "question": saved["question"],
                            "answer": saved["answer"],
                            "citations": saved["citations"],
                            "mock_mode": result.get("mock_mode", False),
                            "mode": result.get("mode", "rag-fallback"),
                            "agent_error": result.get("agent_error"),
                            "created_at": saved["created_at"],
                        },
                        ensure_ascii=False,
                        default=str,
                    )
                    + "\n\n"
                )
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'text': str(exc)[:300]})}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/ingest")
async def ingest():
    """(Re)build the Chroma index from corpus/ + sibling project READMEs."""
    stats = await asyncio.to_thread(rag.ingest_corpus, True)
    return stats


@router.get("/sources")
async def sources():
    items = await asyncio.to_thread(rag.list_sources)
    return {"sources": items}


@router.get("/projects")
async def projects():
    """Project-wise filter options for the UI dropdown (names only, no per-file entries)."""
    items = await asyncio.to_thread(rag.list_projects)
    return {"projects": items}


@router.get("/history")
async def history(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
    items = storage.get_history(limit=limit, offset=offset)
    return {"total": storage.count_all(), "items": items}


@router.get("/history/{item_id}")
async def history_item(item_id: int):
    item: Optional[dict] = storage.get_by_id(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Not found")
    return item


@router.delete("/history/{item_id}")
async def history_delete(item_id: int):
    if not storage.delete_by_id(item_id):
        raise HTTPException(status_code=404, detail="Not found")
    return {"deleted": item_id}


@router.delete("/history")
async def history_clear():
    storage.clear_all()
    return {"cleared": True}
