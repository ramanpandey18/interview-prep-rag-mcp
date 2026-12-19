"""Agent runner (Part 3): streams agent events, falls back to direct RAG transparently.

Modes in the final result:
  agent-mcp     — LangGraph agent answered using MCP tools (normal path with key + MCP server up)
  rag-fallback  — no key / MCP unreachable / LLM error at graph level; answered via Part 1 RAG.
                  `agent_error` says why, so the fallback is never silent.
"""
import asyncio
from typing import AsyncIterator, Dict, Optional

from langchain_core.messages import AIMessage, HumanMessage

from app.agents.graph import _content_to_text, build_graph
from app.agents.mcp_client import get_mcp_tools
from app.core import rag
from app.core.config import has_gemini_key, settings


async def _fallback(question: str, top_k: int, source: Optional[str], error: Optional[str], project: Optional[str] = None) -> Dict:
    result = await asyncio.to_thread(rag.answer_question, question, top_k, source, project)
    result["mode"] = "rag-fallback"
    result["agent_error"] = error
    return result


async def stream_chat(question: str, top_k: int = 4, source: Optional[str] = None, project: Optional[str] = None) -> AsyncIterator[Dict]:
    """Yield events: token / tool / status, ending with {"type": "final", "result": {...}}."""
    if not has_gemini_key():
        result = await _fallback(question, top_k, source, "no GOOGLE_API_KEY configured", project=project)
        yield {"type": "final", "result": result}
        return
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        tools = await get_mcp_tools()
        llm = ChatGoogleGenerativeAI(model=settings.gemini_model, temperature=0)
        graph = build_graph(tools, llm, top_k=top_k, source_filter=source, project_filter=project)
        initial = {
            "messages": [HumanMessage(content=question)],
            "retrieved": [],
            "citations": [],
            "iterations": 0,
        }
        answer, citations = "", []
        async for mode, payload in graph.astream(initial, stream_mode=["messages", "updates"]):
            if mode == "messages":
                chunk, meta = payload
                if isinstance(meta, dict) and meta.get("langgraph_node") == "agent":
                    text = _content_to_text(getattr(chunk, "content", ""))
                    if text:
                        yield {"type": "token", "text": text}
            elif mode == "updates" and isinstance(payload, dict):
                if "tools" in payload:
                    citations = payload["tools"].get("citations", citations)
                    yield {
                        "type": "tool",
                        "text": f"search_documents returned {len(citations)} chunk(s)",
                        "citations": [
                            {"source": c.get("source", ""), "score": c.get("score")}
                            for c in citations
                        ],
                    }
                if "agent" in payload:
                    msgs = payload["agent"].get("messages", [])
                    last = msgs[-1] if msgs else None
                    if isinstance(last, AIMessage) and not getattr(last, "tool_calls", None):
                        answer = _content_to_text(last.content)
        if not answer.strip():
            raise RuntimeError("agent produced no final answer")
        yield {
            "type": "final",
            "result": {
                "answer": answer,
                "citations": citations,
                "mock_mode": False,
                "mode": "agent-mcp",
                "agent_error": None,
            },
        }
    except Exception as exc:
        yield {"type": "status", "text": f"agent path failed ({type(exc).__name__}), falling back to direct RAG"}
        result = await _fallback(question, top_k, source, f"{type(exc).__name__}: {exc}"[:300], project=project)
        yield {"type": "final", "result": result}


async def run_chat(question: str, top_k: int = 4, source: Optional[str] = None, project: Optional[str] = None) -> Dict:
    async for event in stream_chat(question, top_k=top_k, source=source, project=project):
        if event["type"] == "final":
            return event["result"]
    raise RuntimeError("agent stream ended without a final result")
