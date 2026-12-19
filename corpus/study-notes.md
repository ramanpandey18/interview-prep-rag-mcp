# Interview study seed notes

Personal corpus for the RAG app. Add your own .md/.txt files here (or extend this file),
then re-run ingest. Keep secrets and private resume details out of anything you commit.

## Project: gemini-research-assistant (sequential)
- LangGraph + FastAPI + Gemini + DuckDuckGo + SQLite history + minimal UI, port 8000.
- Linear graph: START -> search -> summarize -> cite -> END.
- Web-search summarisation with citations; mock mode without GOOGLE_API_KEY.
- Limitation to state honestly: this is NOT vector RAG (no embeddings/chunking/vector DB).

## Project: customer-support-triage (router + human handoff)
- LangGraph + FastAPI + Gemini structured output + AsyncSqliteSaver + SQLite, port 8001.
- Supervisor classifies intent (billing/technical/sales) + sentiment with
  with_structured_output(ClassificationResult); add_conditional_edges routes to specialists
  using mock tools (lookup_invoice, lookup_ticket, lookup_pricing).
- Stateless vs stateful invocation via thread_id + checkpointer.
- Negative sentiment -> escalation -> interrupt_before human_handoff, resume via API.

## Project: ai-content-studio (reflection loop)
- LangGraph + FastAPI + Gemini + SSE + BackgroundTasks + AsyncSqliteSaver, port 8002.
- Cycle: writer -> critic -> (score < threshold) -> writer; guards max_iterations=3, threshold 8.
- Critic uses with_structured_output(CriticScore).
- Token streaming via astream_events; SSE forwards live token deltas.
- Human approval via interrupt_before + checkpoint; POST /approve resumes.

## UST AI Fullstack Engineer role — topics to master
Covered by the projects above: Python, FastAPI, REST, LangGraph agents, structured output,
stateful agents, human-in-the-loop, SSE streaming, SQLite persistence, mock fallbacks, tests.

Not yet covered (study list):
- MCP (Model Context Protocol): host/client/server, tools/resources/prompts, JSON-RPC,
  stdio vs streamable HTTP; wrap retriever/tools as an MCP server.
- RAG + vector databases: chunking, embeddings, Chroma/pgvector/Qdrant/FAISS, hybrid search,
  reranking, evaluation, grounding/citations, hallucination control.
- Kubernetes + Helm: pods/deployments/services/ingress, ConfigMap/Secret, probes,
  Helm chart structure (Chart.yaml, values.yaml, templates/).
- Observability & security: structured logging, metrics, tracing (OpenTelemetry),
  JWT/API-key auth, prompt injection from retrieved text, secrets handling.
- Go and TypeScript basics; REST vs gRPC (protobuf, streaming).
- LLM inference: serving, quantization, latency/TTFT/throughput benchmarking, Intel accelerators (conceptual).

## Questions this corpus should answer
- How does customer-support-triage escalate to a human?
- How does ai-content-studio prevent infinite reflection loops?
- What are the gaps between my projects and the UST JD?
- How do I explain MCP tools vs resources vs prompts in an interview?
