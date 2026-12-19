# tests/test_mcp.py — Part 2: black-box MCP integration test.
# Seeds a temp Chroma index via the ingest CLI (fake embeddings), boots the real
# MCP server subprocess on a spare port, then speaks MCP (list/call/read/prompt)
# over streamable HTTP. Fully offline.
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
PORT = 8876
URL = f"http://127.0.0.1:{PORT}/mcp"


def _env(tmp_path):
    env = dict(os.environ)
    env.update(
        {
            "GOOGLE_API_KEY": "",
            "EMBEDDING_PROVIDER": "fake",
            "CHROMA_DIR": str(tmp_path / "chroma"),
            "MCP_PORT": str(PORT),
            "PYTHONUNBUFFERED": "1",
        }
    )
    return env


@pytest.fixture(scope="module")
def mcp_url(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mcp")
    env = _env(tmp)
    subprocess.run(
        [sys.executable, "-m", "app.ingest"], cwd=BASE_DIR, env=env,
        check=True, capture_output=True, text=True, timeout=180,
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "app.mcp_server"], cwd=BASE_DIR, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        deadline = time.time() + 60
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"MCP server exited early:\n{proc.stdout.read() if proc.stdout else ''}")
            try:
                with socket.create_connection(("127.0.0.1", PORT), timeout=1):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError("MCP server did not start in 60s")
        yield URL
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


async def _exercise(url):
    from mcp import ClientSession

    try:
        from mcp.client.streamable_http import streamable_http_client
    except ImportError:  # older SDK name
        from mcp.client.streamable_http import streamablehttp_client as streamable_http_client

    async with streamable_http_client(url) as (read, write, *_):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = {t.name for t in tools.tools}
            result = await session.call_tool(
                "search_documents", {"query": "interrupt_before human_handoff", "top_k": 2}
            )
            payload = json.loads(result.content[0].text)
            sources = await session.read_resource("corpus://sources")
            prompt = await session.get_prompt("interview_coach", {"topic": "MCP"})
            return names, payload, sources, prompt


def test_mcp_tools_resource_and_prompt(mcp_url):
    names, payload, sources, prompt = asyncio.run(_exercise(mcp_url))
    assert {"search_documents", "list_sources", "rebuild_index"} <= names
    assert payload["count"] >= 1
    assert payload["hits"][0]["source"]
    assert "study-notes.md" in sources.contents[0].text
    assert "MCP" in prompt.messages[0].content.text
