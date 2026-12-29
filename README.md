# AI model inventory

- Chat / answer generation and MCP tool-calling agent: Google Gemini `gemini-3.5-flash-lite` (configurable with `GEMINI_MODEL`).
- Embeddings: Google Gemini `gemini-embedding-001` (configurable with `GEMINI_EMBED_MODEL`); deterministic fake embeddings are used in offline/mock mode.
- Reranking: none configured.

# Interview Prep RAG+MCP — study assistant over your own docs

Ask interview questions; answers are grounded in retrieved chunks from your corpus
(`corpus/*.md|txt` + sibling project READMEs) with citations. Built in 4 parts:

| Part | Scope | Status |
|---|---|---|
| 1 | RAG core: chunk → Gemini/fake embeddings → Chroma local → `POST /api/ask` + UI | ✅ |
| 2 | MCP server (`FastMCP`, streamable HTTP :8765): `search_documents` / `list_sources` / `rebuild_index` tools, `corpus://sources` resource, `interview_coach` prompt | ✅ |
| 3 | LangGraph agent consuming MCP tools (`MultiServerMCPClient`) → `POST /api/chat`, SSE `GET /api/chat/stream`, UI mode toggle | ✅ |
| 4 | Request logging + health checks, `STUDY.md` interview map, Docker Compose + Helm stretch | ✅ |

**Stack:** FastAPI + LangGraph + LangChain (text splitters, Google GenAI) + MCP Python SDK + Chroma (local persistent) + SQLite history + vanilla UI.

## Architecture

```
corpus/*.md|txt (+ sibling READMEs) ──chunk/embed──► Chroma (data/chroma)
                                                          ▲ search_documents()
Gemini embeddings ────────────────────────────────────────┘
   MCP Server (:8765/mcp)  tools: search_documents · list_sources · rebuild_index
        │  resource corpus://sources · prompt interview_coach
   LangGraph agent: agent(LLM+MCP tools) ⇄ tools   (max 5 turns, forced top_k/source)
        │
   FastAPI (:8003)  /api/ask (direct RAG) · /api/chat + /api/chat/stream (agent) · UI · history
```

Fallback rule: if there is no Gemini key, the MCP server is down, or the agent errors,
chat transparently falls back to direct RAG and reports `mode="rag-fallback"` + `agent_error`
(never silent). Direct `POST /api/ask` always works without MCP.

## Run — local (3 terminals)

```bash
pip install -r requirements.txt
cp .env.example .env        # add GOOGLE_API_KEY
python -m app.ingest        # (re)build Chroma index  ->  python -m app.mcp_server   (:8765)
uvicorn app.main:app --reload --port 8003                                  (:8003 UI + API)
```

- UI: http://localhost:8003 — mode toggle (Agent+MCP streamed / Direct RAG), source filter, citation cards, history, health badge shows MCP connectivity.
- Swagger: http://localhost:8003/docs
- MCP Inspector: `npx @modelcontextprotocol/inspector` → transport Streamable HTTP → `http://127.0.0.1:8765/mcp` (list tools, call `search_documents`, read `corpus://sources`).
- Without `GOOGLE_API_KEY`: deterministic fake embeddings + extractive mock answers for `/api/ask`; chat falls back to the same. Set the key for real semantic answers.

## Run — Docker Compose (stretch)

```bash
docker compose up --build     # api :8003, mcp :8765, shared ragdata volume; .env supplies the key
python -m app.ingest          # NOTE: run inside a container to seed the shared volume, e.g.
                              # docker compose run --rm api python -m app.ingest
```

Kubernetes: see `charts/interview-prep/` (Helm; expects an external Secret named per `values.yaml`).
See `STUDY.md` for the JD→code→likely-questions map and honest gaps (Go/TS/gRPC not in this repo).

## Endpoints

- `POST /api/ask` `{question, top_k?, source?}` → direct-RAG answer + citations (Part 1)
- `POST /api/chat` same body → agent answer; `mode` = `agent-mcp` | `rag-fallback`, `agent_error` when fallback
- `GET /api/chat/stream?q=&top_k=&source=` → SSE `token`/`tool`/`status` events, final `final` event (persisted)
- `POST /api/ingest` → rebuild index stats · `GET /api/sources` · `GET /api/projects` (UI filter: project names only; request bodies also accept `project` alongside `source`)
- `GET /api/history`, `GET /api/history/{id}`, `DELETE /api/history/{id}`, `DELETE /api/history`
- `GET /api/health` → index size, embedding provider, `mcp_connected`, tool count, `mcp_url`

```bash
curl -X POST http://localhost:8003/api/chat -H "Content-Type: application/json" \
  -d '{"question":"How does customer-support-triage handle human handoff?","top_k":4}'
curl -N "http://localhost:8003/api/chat/stream?q=How%20does%20ai-content-studio%20prevent%20infinite%20loops%3F"
```

## Tests (fully offline: fake embeddings, temp Chroma/SQLite, MCP subprocess on :8876)

```bash
python -m pytest tests/ -q     # Part 1 API + Part 3 fallback/stream + Part 2 MCP integration
```

## Storage & safety
`data/history.db`, `data/chroma/` — gitignored. `.env` (real key) gitignored, never copy it into
Docker images/Helm values; use Compose `env_file` locally and a K8s Secret in cluster.
Ingest currently rebuilds the whole collection (small corpus; incremental hash-upsert is the noted next step).

## Systems used

- Python 3.11
- FastAPI
- Uvicorn
- Pydantic / pydantic-settings
- LangGraph
- LangChain (core, text splitters, langchain-google-genai)
- Gemini chat model (`gemini-3.5-flash-lite`)
- Gemini embedding model (`gemini-embedding-001`; deterministic fake embeddings offline/in tests)
- MCP Python SDK (`FastMCP` server)
- langchain-mcp-adapters (MCP client)
- ChromaDB (local vector DB)
- SQLite
- HTML / CSS / JavaScript (minimal UI)
- SSE (streaming chat)
- pytest
- Docker / Docker Compose
- Helm (chart in `charts/`, not deployed to a cluster)

## Corpus: docs + codebase

Local ingest = `corpus/*.md|txt` (incl. `test-questions.md`) + sibling project READMEs +
**Python codebase** (`app/**/*.py` of ai-content-studio, customer-support-triage,
gemini-research-assistant, interview-prep-rag-mcp; `research-agent/research-agent/backend/**/*.py`),
so you can ask "where/why is X in file Y" with source citations. The standalone Docker image
only contains `corpus/`, but Compose mounts the sibling repos read-only at `/ai-projects`
(`PROJECTS_DIR`), so `docker compose run --rm api python -m app.ingest` builds the same
full index in-container. Re-run ingest after README/code changes (local: `python -m app.ingest`).
