"""Core RAG: load corpus -> chunk -> embed (Gemini/fake) -> Chroma -> retrieve -> answer.

Part 1 scope: standalone retriever used directly by FastAPI.
Part 2 will wrap search_documents() as MCP tools — same function, no rewrite.
"""
import hashlib
import time
from pathlib import Path
from typing import Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaClientSettings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import BASE_DIR, effective_embedding_provider, has_gemini_key, settings

SIBLING_PROJECTS = ["ai-content-studio", "customer-support-triage", "gemini-research-assistant"]
# Repos whose Python codebase (app/**.py) is also embedded, so questions like
# "where is X implemented / why does file Y look like this" can be answered with citations.
CODE_PROJECTS = SIBLING_PROJECTS + ["research-agent"]


def get_embeddings():
    if effective_embedding_provider() == "fake":
        try:
            from langchain_core.embeddings.fake import DeterministicFakeEmbedding
        except ImportError:  # pragma: no cover - import path varies by langchain version
            from langchain_core.embeddings import DeterministicFakeEmbedding
        return DeterministicFakeEmbedding(size=64)
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    # langchain-google-genai requires an explicit embedding model (no library default).
    model = settings.gemini_embed_model or "gemini-embedding-001"
    return GoogleGenerativeAIEmbeddings(model=model)


def _embed_texts(embeddings, texts: List[str]) -> List[List[float]]:
    """Embed in paced batches. Gemini free tier allows 100 embed items/min (429 beyond),
    so real embeddings go 90-at-a-time with a pause between batches; fake/test embeddings
    skip pacing. Without this a ~330-chunk codebase ingest dies mid-rebuild."""
    if effective_embedding_provider() == "fake":
        return embeddings.embed_documents(texts)
    vectors: List[List[float]] = []
    batch_size = max(1, settings.embed_batch_size)
    for start in range(0, len(texts), batch_size):
        vectors.extend(embeddings.embed_documents(texts[start : start + batch_size]))
        if start + batch_size < len(texts):
            time.sleep(settings.embed_batch_pause_seconds)
    return vectors


def _client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=settings.chroma_dir,
        settings=ChromaClientSettings(anonymized_telemetry=False),
    )


def _collection(create: bool = True):
    client = _client()
    if create:
        return client.get_or_create_collection(
            settings.collection_name, metadata={"hnsw:space": "cosine"}
        )
    return client.get_collection(settings.collection_name)


def count_documents() -> int:
    try:
        return _collection().count()
    except Exception:
        return 0


def _code_search_dirs(label: str, root: Path) -> List[Path]:
    # research-agent nests its backend at research-agent/backend; the others use app/.
    if label == "research-agent":
        return [root / "research-agent" / "backend"]
    return [root / "app"]


def load_code_documents(roots=None) -> List[Document]:
    """Python source files from sibling repos + this repo (skips __pycache__).

    `roots` is an optional [(label, Path)] override (used by tests)."""
    if roots is None:
        projects_root = settings.projects_root
        roots = [(name, projects_root / name) for name in CODE_PROJECTS]
        # In Docker BASE_DIR is /app — label it with the real repo name, not "app/app/...".
        own_label = "interview-prep-rag-mcp" if BASE_DIR.name == "app" else BASE_DIR.name
        roots.append((own_label, BASE_DIR))
    docs: List[Document] = []
    for label, root in roots:
        root = Path(root)
        for search_dir in _code_search_dirs(label, root):
            if not search_dir.exists():
                continue
            for path in sorted(search_dir.rglob("*.py")):
                if "__pycache__" in path.parts:
                    continue
                rel = path.relative_to(root).as_posix()
                docs.append(
                    Document(
                        page_content=path.read_text(encoding="utf-8", errors="ignore"),
                        metadata={"source": f"{label}/{rel}", "project": label},
                    )
                )
    return docs


def load_corpus_documents() -> List[Document]:
    """Corpus md/txt + sibling READMEs + Python codebase (ai-projects layout, missing pieces skipped)."""
    docs: List[Document] = []
    corpus_dir = Path(settings.corpus_dir)
    if corpus_dir.exists():
        for path in sorted(corpus_dir.glob("*.md")) + sorted(corpus_dir.glob("*.txt")):
            docs.append(
                Document(
                    page_content=path.read_text(encoding="utf-8", errors="ignore"),
                    metadata={"source": path.name, "project": "corpus"},
                )
            )
    projects_root = settings.projects_root
    for name in SIBLING_PROJECTS:
        readme = projects_root / name / "README.md"
        if readme.exists():
            docs.append(
                Document(
                    page_content=readme.read_text(encoding="utf-8", errors="ignore"),
                    metadata={"source": f"{name}/README.md", "project": name},
                )
            )
    docs.extend(load_code_documents())
    return docs


def chunk_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    return splitter.split_documents(documents)


def ingest_documents(documents: List[Document], rebuild: bool = True) -> Dict:
    """Embed + store all chunks. Part 1 rebuilds the collection (small corpus);
    incremental hash-based upsert is a later hardening step."""
    chunks = chunk_documents(documents)
    if not chunks:
        return {"files": len(documents), "chunks": 0, "sources": [], "embedding_provider": effective_embedding_provider()}

    # Embed BEFORE touching the live collection: a quota/network failure mid-ingest
    # must not wipe the previously built index.
    embeddings = get_embeddings()
    texts = [c.page_content for c in chunks]
    metadatas = [
        {k: str(v) for k, v in c.metadata.items()} for c in chunks
    ]
    ids = [
        f"{c.metadata.get('source', 'doc')}:{i}:{hashlib.md5(t.encode()).hexdigest()[:8]}"
        for i, (c, t) in enumerate(zip(chunks, texts))
    ]
    vectors = _embed_texts(embeddings, texts)

    client = _client()
    if rebuild:
        try:
            client.delete_collection(settings.collection_name)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        settings.collection_name, metadata={"hnsw:space": "cosine"}
    )
    collection.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metadatas)
    return {
        "files": len(documents),
        "chunks": len(chunks),
        "sources": sorted({c.metadata.get("source", "") for c in chunks}),
        "embedding_provider": effective_embedding_provider(),
    }


def ingest_corpus(rebuild: bool = True) -> Dict:
    return ingest_documents(load_corpus_documents(), rebuild=rebuild)


def search_documents(query: str, top_k: int = 4, source: Optional[str] = None, project: Optional[str] = None) -> List[Dict]:
    collection = _collection()
    total = collection.count()
    if total == 0:
        return []
    embeddings = get_embeddings()
    kwargs = {
        "query_embeddings": [embeddings.embed_query(query)],
        "n_results": min(top_k, total),
        "include": ["documents", "metadatas", "distances"],
    }
    conditions = []
    if source:
        conditions.append({"source": source})
    if project:
        conditions.append({"project": project})
    if len(conditions) == 1:
        kwargs["where"] = conditions[0]
    elif conditions:
        kwargs["where"] = {"$and": conditions}
    result = collection.query(**kwargs)
    hits: List[Dict] = []
    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]
    for text, meta, dist in zip(docs, metas, dists):
        meta = meta or {}
        hits.append(
            {
                "text": text,
                "source": meta.get("source", "unknown"),
                "project": meta.get("project", ""),
                # Chroma cosine distance -> similarity score for display.
                "score": round(1 - float(dist), 4) if dist is not None else None,
            }
        )
    return hits


def list_sources() -> List[str]:
    try:
        result = _collection().get(include=["metadatas"])
    except Exception:
        return []
    metas = result.get("metadatas") or []
    return sorted({(m or {}).get("source", "") for m in metas if (m or {}).get("source")})


def list_projects() -> List[str]:
    """Distinct project names in the index (UI filter options — project-wise, not per-file)."""
    try:
        result = _collection().get(include=["metadatas"])
    except Exception:
        return []
    metas = result.get("metadatas") or []
    return sorted({(m or {}).get("project", "") for m in metas if (m or {}).get("project")})


def dedupe_hits(hits: List[Dict]) -> List[Dict]:
    """Drop exact duplicate chunks (agents often search twice and re-retrieve the same chunks;
    without this the UI shows the same citation card repeatedly)."""
    seen = set()
    unique: List[Dict] = []
    for hit in hits or []:
        key = (hit.get("source", ""), hit.get("text", ""))
        if key in seen:
            continue
        seen.add(key)
        unique.append(hit)
    return unique


def _response_text(content) -> str:
    """Gemini may return content as a str or a list of content blocks
    ({type: text, text: ..., extras: {...}}); extract just the text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("text"):
                parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content)


def build_answer(question: str, hits: List[Dict]) -> tuple[str, bool]:
    """Returns (answer, mock_mode). Gemini grounded answer if configured, else extractive mock."""
    if not hits:
        return "No relevant documents found in the corpus yet. Run ingest first (POST /api/ingest or: python -m app.ingest).", effective_embedding_provider() == "fake"
    if has_gemini_key() and effective_embedding_provider() == "gemini":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            context = "\n\n".join(
                f"[{i}] (source: {h['source']}) {h['text']}" for i, h in enumerate(hits, 1)
            )
            prompt = (
                "Answer the question using ONLY the context below. "
                "Cite sources like [source-name]. If the context does not contain the answer, say so.\n\n"
                f"Context:\n{context}\n\nQuestion: {question}"
            )
            llm = ChatGoogleGenerativeAI(model=settings.gemini_model, temperature=0)
            response = llm.invoke(prompt)
            return _response_text(getattr(response, "content", response)), False
        except Exception:
            pass  # fall through to extractive mock so the demo never hard-fails
    excerpts = "\n\n".join(
        f"[{h['source']}] {' '.join(h['text'].split())[:400]}" for h in hits
    )
    return f"Mock answer (no GOOGLE_API_KEY configured) — top retrieved excerpts:\n\n{excerpts}", True


def answer_question(question: str, top_k: int = 4, source: Optional[str] = None, project: Optional[str] = None) -> Dict:
    hits = search_documents(question, top_k=top_k, source=source, project=project)
    answer, mock_mode = build_answer(question, hits)
    return {"answer": answer, "citations": hits, "mock_mode": mock_mode}
