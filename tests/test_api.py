from langchain_core.documents import Document

from app.core import rag


def test_health_mock_mode(client, monkeypatch):
    # Hermetic: pretend MCP is unreachable even if a dev server happens to run on :8765.
    async def _boom():
        raise RuntimeError("no MCP server in tests")

    monkeypatch.setattr("app.api.routes.get_mcp_tools", _boom)
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["gemini_configured"] is False
    assert data["embedding_provider"] == "fake"
    assert data["documents_indexed"] >= 1
    # MCP server is not running under test_api; health must report that, not fail.
    assert data["mcp_connected"] is False
    assert data["mcp_url"].endswith("/mcp")


def test_ask_returns_citation_and_persists(client):
    r = client.post("/api/ask", json={"question": "How does triage escalate to a human?", "top_k": 2})
    assert r.status_code == 200
    data = r.json()
    assert data["mock_mode"] is True
    assert "interrupt_before" in data["answer"]
    assert data["citations"][0]["source"] == "study-notes.md"

    hist = client.get("/api/history").json()
    assert hist["total"] == 1
    assert hist["items"][0]["id"] == data["id"]


def test_ask_validation(client):
    r = client.post("/api/ask", json={"question": "hi"})
    assert r.status_code == 422


def test_ask_source_filter(client):
    r = client.post("/api/ask", json={"question": "escalation?", "source": "nope.md"})
    assert r.status_code == 200
    assert r.json()["citations"] == []

    r = client.post("/api/ask", json={"question": "escalation?", "source": "study-notes.md"})
    assert r.json()["citations"][0]["source"] == "study-notes.md"


def test_project_filter_and_projects_endpoint(client):
    # Seeded fixture doc has project="corpus" (see conftest) — project-wise, not per-file.
    assert client.get("/api/projects").json()["projects"] == ["corpus"]
    r = client.post("/api/ask", json={"question": "escalation?", "project": "corpus"})
    assert r.json()["citations"][0]["source"] == "study-notes.md"
    r = client.post("/api/ask", json={"question": "escalation?", "project": "nope"})
    assert r.json()["citations"] == []
    # Agent fallback path honours the same filter.
    r = client.post("/api/chat", json={"question": "escalation?", "project": "corpus"})
    assert r.json()["citations"][0]["source"] == "study-notes.md"


def test_history_get_and_delete(client):
    rid = client.post("/api/ask", json={"question": "How does triage escalate?"}).json()["id"]
    assert client.get(f"/api/history/{rid}").status_code == 200
    assert client.delete(f"/api/history/{rid}").status_code == 200
    assert client.get(f"/api/history/{rid}").status_code == 404


def test_sources_and_ingest_endpoint(client):
    assert client.get("/api/sources").json()["sources"] == ["study-notes.md"]
    r = client.post("/api/ingest")
    assert r.status_code == 200
    stats = r.json()
    assert stats["embedding_provider"] == "fake"
    assert stats["chunks"] >= 1
    assert "study-notes.md" in stats["sources"]


def test_chat_fallback_without_key(client):
    # No GOOGLE_API_KEY in tests -> agent path must fall back to direct RAG, transparently.
    r = client.post("/api/chat", json={"question": "How does triage escalate to a human?"})
    assert r.status_code == 200
    data = r.json()
    assert data["mode"] == "rag-fallback"
    assert "GOOGLE_API_KEY" in data["agent_error"]
    assert data["citations"][0]["source"] == "study-notes.md"


def test_chat_stream_final_event(client):
    import json as _json

    with client.stream("GET", "/api/chat/stream", params={"q": "How does triage escalate?"}) as r:
        assert r.status_code == 200
        events = []
        for line in r.iter_lines():
            if line.startswith("data:"):
                events.append(_json.loads(line[5:].strip()))
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 1
    assert finals[0]["citations"][0]["source"] == "study-notes.md"
    assert client.get("/api/history").json()["total"] >= 1  # stream final was persisted


def test_load_code_documents(tmp_path):
    app_dir = tmp_path / "app" / "graph"
    app_dir.mkdir(parents=True)
    (app_dir / "builder.py").write_text("def build():\n    pass\n")
    cache = app_dir / "__pycache__"
    cache.mkdir()
    (cache / "builder.cpython-311.pyc.py").write_text("junk")
    docs = rag.load_code_documents(roots=[("demo", tmp_path)])
    assert [d.metadata["source"] for d in docs] == ["demo/app/graph/builder.py"]
    assert docs[0].metadata["project"] == "demo"


def test_embed_texts_batches(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "embedding_provider", "fake")
    seen = []

    class Recorder:
        def embed_documents(self, texts):
            seen.append(len(texts))
            return [[0.0]] * len(texts)

    out = rag._embed_texts(Recorder(), ["t"] * 10)
    assert len(out) == 10
    assert seen == [10]  # fake provider: single unpaced call


def test_dedupe_hits():
    hits = [
        {"source": "a.py", "text": "same chunk", "score": 0.9},
        {"source": "a.py", "text": "same chunk", "score": 0.9},
        {"source": "b.py", "text": "same chunk", "score": 0.8},
    ]
    assert rag.dedupe_hits(hits) == [hits[0], hits[2]]


def test_projects_dir_override(tmp_path, monkeypatch):
    # Docker Compose mounts siblings at PROJECTS_DIR; loader must read code from there.
    from app.core.config import settings

    app_dir = tmp_path / "ai-content-studio" / "app"
    app_dir.mkdir(parents=True)
    (app_dir / "main.py").write_text("x = 1\n")
    monkeypatch.setattr(settings, "projects_dir", str(tmp_path))
    sources = [d.metadata["source"] for d in rag.load_code_documents()]
    assert "ai-content-studio/app/main.py" in sources


def test_chunking_preserves_metadata():
    docs = [Document(page_content="word " * 500, metadata={"source": "big.md", "project": "x"})]
    chunks = rag.chunk_documents(docs)
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "big.md" for c in chunks)


def test_extract_hits_handles_mcp_shapes():
    # Shapes seen from langchain-mcp-adapters tool results in the wild.
    from app.agents.graph import _extract_hits

    hit = {"text": "chunk text", "source": "a.md", "project": "p", "score": 0.9}
    assert _extract_hits({"hits": [hit], "count": 1}) == [hit]
    assert _extract_hits([{"type": "text", "text": '{"hits": [{"text": "t", "source": "b.md"}]}'}]) == [
        {"text": "t", "source": "b.md", "project": "", "score": None}
    ]
    assert _extract_hits('{"hits": [{"text": "t", "source": "c.md", "score": 0.1}]}')[0]["source"] == "c.md"
    assert _extract_hits("not json") == []

    # Gemini sometimes returns content-block lists (with extras) instead of a plain string.
    from app.core.rag import _response_text

    blocks = [{"type": "text", "text": "hello ", "extras": {"signature": "x"}}, {"type": "text", "text": "world"}]
    assert _response_text(blocks) == "hello world"
    assert _response_text("plain") == "plain"
