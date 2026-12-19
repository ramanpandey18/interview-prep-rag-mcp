from typing import List, Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)
    source: Optional[str] = None
    # Project-wise filter (UI dropdown) — e.g. "customer-support-triage". Wins over file list in the UI.
    project: Optional[str] = None


class Citation(BaseModel):
    source: str
    text: str
    score: Optional[float] = None


class AskResponse(BaseModel):
    id: int
    question: str
    answer: str
    citations: List[Citation] = []
    mock_mode: bool = False
    created_at: str


class ChatResponse(AskResponse):
    # "agent-mcp" (LangGraph + MCP tools) or "rag-fallback" (direct RAG, see agent_error).
    mode: str = "rag-fallback"
    agent_error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str = "ok"
    gemini_configured: bool = False
    embedding_provider: str = "fake"
    model: str = ""
    documents_indexed: int = 0
    mcp_connected: bool = False
    mcp_tools: int = 0
    mcp_url: str = ""
