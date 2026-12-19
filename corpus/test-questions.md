# Test questions — project flow (ask these to the RAG assistant or in interviews)

## gemini-research-assistant (sequential, :8000)
1. What is the full flow from user query to final answer? Which file implements each step?
2. Where is the LangGraph graph built, and what are its nodes and edges?
3. How does mock mode work without GOOGLE_API_KEY? Which node falls back first?
4. Where is history saved, and which endpoints read/delete it?
5. How does SSE streaming (`/api/research/stream`) work step by step?

## customer-support-triage (router + handoff, :8001)
6. Trace one message: supervisor -> specialist -> responder. Which files/functions?
7. How does `with_structured_output(ClassificationResult)` work here? What fields does it return?
8. billing/technical/sales: which mock tool does each specialist call, and where are tools defined?
9. Stateless vs stateful chat: what changes in the request, graph compile, and storage?
10. When exactly does human_handoff trigger (sentiment + confidence)? How does resume work?

## ai-content-studio (reflection loop, :8002)
11. Trace one job: create -> writer -> critic -> ? -> editor -> approval. Which files?
12. How does the critic loop terminate? Where are max_iterations and critic_threshold enforced?
13. How does token streaming over SSE work (`astream_events` -> DB polling -> token events)?
14. How does human approval pause/resume the graph (`interrupt_before` + checkpoint)?
15. Where is job state stored, and how does `GET /{job_id}/state` use the checkpointer?

## research-agent (Planner -> Researcher -> Writer, :8000 backend + React :5173)
16. How do the 3 agents pass state in `graph.py`? What does each agent file do?
17. Where is the Groq client created, and what happens if GROQ_API_KEY is missing?
18. How does the React frontend call the backend (`POST /research`)? Which file/component?
19. Backend vs gemini-research-assistant: same search->summarize idea, different orchestration — compare.

## interview-prep-rag-mcp (this repo, :8003 + MCP :8765)
20. Trace a `/api/chat` request: UI -> FastAPI -> LangGraph -> MCP tool -> Chroma -> Gemini -> answer.
21. How does ingest work now (md/txt + READMEs + .py codebase)? Which function loads code files?
22. What is `top_k`, and where is it forced in `tools_node` instead of trusting the LLM?
23. MCP server vs client: which files? Tools vs resource vs prompt examples in this repo?
24. When does chat fall back to direct RAG (`mode=rag-fallback`), and how would I know?
25. Where are fake embeddings used vs real Gemini embeddings? How to switch?
26. Docker vs local run: what differs in corpus (6 vs 21+ chunks) and MCP URL?

## Cross-project / interview
27. Compare the 4 LangGraph patterns: sequential, router, reflection cycle, planner pipeline.
28. Which patterns use conditional edges, cycles, structured output, checkpointers, HITL?
29. If I get stuck in file X (name it), which files/nodes should I read first, in what order?
30. What is NOT in these projects that the UST JD asks for (MCP is now in interview-prep, what else)?
