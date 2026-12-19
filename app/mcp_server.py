"""MCP server (Part 2): exposes the Part 1 RAG retriever as MCP tools/resources/prompt.

Run standalone:  python -m app.mcp_server        (streamable HTTP on MCP_HOST:MCP_PORT, default :8765/mcp)
Inspect it with: npx @modelcontextprotocol/inspector  ->  http://127.0.0.1:8765/mcp

Interview concepts: MCP host/client/server split; tools (model-callable functions)
vs resources (app-read data) vs prompts (reusable templates); JSON-RPC under the hood;
stdio transport for local tools vs streamable HTTP for remote/shared servers.
"""
import json

from mcp.server.fastmcp import FastMCP

from app.core import rag
from app.core.config import settings

mcp = FastMCP(
    "interview-prep-rag",
    instructions=(
        "Read-only access to the owner's interview-prep corpus (project READMEs + study notes) "
        "via a local Chroma vector index. Use search_documents to ground answers in retrieved chunks."
    ),
    host=settings.mcp_host,
    port=settings.mcp_port,
)


@mcp.tool()
def search_documents(query: str, top_k: int = 4, source: str | None = None, project: str | None = None) -> dict:
    """Semantic search over the interview corpus.

    Args:
        query: natural-language question or keywords.
        top_k: number of chunks to return (1-10).
        source: optional exact source-file filter, e.g. "customer-support-triage/README.md".
        project: optional project-wise filter, e.g. "customer-support-triage" (preferred in UI).
    """
    top_k = max(1, min(int(top_k or 4), 10))
    hits = rag.search_documents(query, top_k=top_k, source=source or None, project=project or None)
    return {"hits": hits, "count": len(hits)}


@mcp.tool()
def list_sources() -> dict:
    """List indexed corpus sources (for filtering search_documents)."""
    return {"sources": rag.list_sources()}


@mcp.tool()
def list_projects() -> dict:
    """List indexed project names (project-wise filter options for search_documents)."""
    return {"projects": rag.list_projects()}


@mcp.tool()
def rebuild_index() -> dict:
    """Rebuild the Chroma index from corpus/ + sibling project READMEs. Expensive-ish; manual use."""
    return rag.ingest_corpus(rebuild=True)


@mcp.resource("corpus://sources")
def sources_resource() -> str:
    """Indexed corpus sources as JSON (resource = client/app-read data, not a tool call)."""
    return json.dumps({"sources": rag.list_sources()}, indent=2)


@mcp.prompt()
def interview_coach(topic: str = "MCP") -> str:
    """Reusable prompt template: coach me on <topic> using corpus evidence, interview style."""
    return (
        f"You are an interview coach. Quiz me on: {topic}. "
        "First use search_documents to ground the topic in my project corpus, "
        "then ask one question at a time, wait for my answer, and grade it against the retrieved evidence."
    )


def main():
    print(f"MCP server starting on {settings.mcp_url} (transport=streamable-http)")
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
