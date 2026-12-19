"""MCP client side (Part 3): discovers tools from the Part 2 MCP server and caches them.

The converted LangChain tools each manage their own MCP session per call
(langchain-mcp-adapters), so caching the tool list once at startup is safe.
"""
import asyncio
from typing import List, Optional

from langchain_core.tools.base import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.core.config import settings

_cache: Optional[List[BaseTool]] = None
_lock = asyncio.Lock()


def _client() -> MultiServerMCPClient:
    return MultiServerMCPClient(
        {"rag": {"url": settings.mcp_url, "transport": "streamable_http"}}
    )


async def get_mcp_tools() -> List[BaseTool]:
    global _cache
    if _cache is not None:
        return _cache
    async with _lock:
        if _cache is None:
            _cache = await _client().get_tools()
    return _cache
