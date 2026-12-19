# STUDY.md — UST AI Fullstack interview map for this repo

Use this file's questions as prompts to the app itself (it grounds answers in `corpus/` + sibling READMEs).
For each row: be able to explain it in ~2 minutes + point at the file that proves it.

## JD responsibility → where it lives here → likely questions

| JD asks for | Prove it with | Be ready to answer |
|---|---|---|
| End-to-end agentic app (UI → API → agent → tools → data) | `app/static/index.html` → `app/api/routes.py` → `app/agents/graph.py` → MCP tools → `app/core/rag.py` → Chroma | Walk the 60-second demo; where does each layer sit and who calls whom? |
| FastAPI / REST services | `app/main.py`, `app/api/routes.py` (`/api/ask`, `/api/chat`, `/api/ingest`, history) | Async endpoints + `asyncio.to_thread` for sync Chroma/LLM calls; Pydantic validation (422s); lifespan startup |
| Agentic AI + MCP | `app/mcp_server.py`, `app/agents/mcp_client.py`, `app/agents/graph.py` | MCP host/client/server; tools vs resources vs prompts; JSON-RPC; stdio vs streamable HTTP; why cache `get_tools()` once (stateless per-call sessions in the adapter) |
| RAG + vector DB + enterprise data | `app/core/rag.py` (load → chunk 800/120 with `source`/`project` metadata → embed → Chroma cosine → top-k) | Chunk-size/overlap tradeoffs; embedding model = meaning vector, LLM ≠ embeddings; cosine distance→similarity score; source-filtered search (`where`) |
| LLM inference / grounded answers | `rag.build_answer`, agent system prompt | Grounding: answer only from chunks + cite `[source]`; hallucination control; retrieved text is untrusted data (prompt injection) |
| Observability | `app/main.py` request-logging middleware (method/path/status/ms), `/api/health` (index size, embedding provider, MCP connectivity + tool count) | What you'd add next: OpenTelemetry traces per agent turn/tool call, metrics (latency histograms, tool error rate), structured JSON logs with request-id |
| Security / access control | `.env` gitignored + `.env.example`; Pydantic length limits; system prompt injection rule; forced `top_k`/`source` args in `tools_node` | Secrets never in git/images (Docker secret / K8s Secret via `envFrom`); auth would go in FastAPI dependency (API key/JWT) before `/chat`; MCP tools here are read-only except explicit `rebuild_index` |
| Deployment (stretch, present) | `Dockerfile`, `docker-compose.yml`, `charts/interview-prep/` | Compose: two services, shared `ragdata` volume, `MCP_URL_OVERRIDE` for service DNS. Helm: one Deployment (api+mcp containers, shared volume), two Services, optional Ingress, config via values + external Secret |
| Reliability patterns | Agent loop guard `MAX_AGENT_TURNS=5`; transparent `rag-fallback` with `agent_error`; tool exceptions become ToolMessages | Infinite-loop prevention (same idea as content-studio reflection guard); why never fail silently; idempotent-ish rebuild ingest tradeoffs |

## Concept contrasts to have cold

- **Chunking**: too small → no context per chunk, noisy retrieval; too large → mixed topics, wasted tokens. Overlap keeps facts at boundaries.
- **Vector search vs keyword (BM25)**: vectors find paraphrases, BM25 wins exact codes/IDs → production answer is usually hybrid + reranking (not implemented here; say so).
- **Chroma vs FAISS vs Qdrant/pgvector**: FAISS = in-process library, no server/persistence story; Chroma = local persistent dev store; Qdrant/pgvector = server-grade (filtering, scaling, ops) — `rag.py` isolates the store so swapping is one file.
- **MCP vs REST vs gRPC**: REST = app-facing APIs for clients; gRPC = typed, streaming service-to-service (protobuf); MCP = standard tool/context protocol so any MCP host (IDE, agent) can reuse the same tools without bespoke glue.
- **Tools vs resources vs prompts (MCP)**: tools = model-callable functions with side effects/parameters; resources = read-only context data (`corpus://sources`); prompts = reusable user-controlled templates (`interview_coach`).
- **Embeddings are not the LLM**: separate models/endpoints; embedding dimensions/similarity space must stay consistent per collection — never mix providers in one index (rebuild required, which is exactly what ingest does).
- **Agent loop**: LLM → tool calls → ToolMessages → LLM … until no tool calls or turn cap. Streaming tokens via LangGraph `astream` modes `messages` + `updates` (`app/agents/runner.py`).
- **Mock/fake providers**: deterministic fake embeddings keep the same contract offline for tests; semantic quality requires the real embedding model.

## Honest gaps (say these before the interviewer finds them)
- Go, TypeScript, gRPC: **not in this repo** (Python/FastAPI only) — prepare fundamentals separately; don't claim this project covers them.
- No auth, no hybrid search/reranker, no incremental ingest (full rebuild), single-process Chroma + SQLite.
- Intel accelerators / LLM serving benchmarks: conceptual only — know TTFT, tokens/sec, p50/p95 latency, quantization effects; this app calls a hosted Gemini API.
- K8s chart is a starting point (emptyDir data, external Secret expected), not production HA.

## Self-test questions (ask the app, then answer out loud without it)
1. Why chunk at 800 with 120 overlap? What breaks at 100 or 4000?
2. How does `source` filtering work in Chroma, and why keep `project` metadata?
3. Trace one `/api/chat/stream` request through every file. Where could it fail, and what does the user see?
4. Why does the agent force `top_k`/`source` instead of trusting the LLM's tool args?
5. MCP server dies mid-demo: what breaks, what falls back, what does `/api/health` show?
6. Tools vs resources vs prompts — give one example of each from this repo.
7. stdio vs streamable HTTP: when is each right?
8. How would you swap Chroma for Qdrant with minimal changes?
9. How do you stop a prompt-injected document chunk from hijacking the agent?
10. What metrics/traces would you add before putting this behind enterprise traffic?
11. REST vs gRPC for the agent↔MCP-tool hop? (Trick: MCP has its own transport; gRPC would be for internal services you own.)
12. How would you benchmark TTFT/throughput if this LLM ran self-hosted?
13. Re-ingest after adding a new project README: what happens to old chunks/embeddings?
14. Why cache MCP tool discovery, and what invalidates the cache?
15. What does `rag-fallback` mode tell an interviewer about production judgment?
