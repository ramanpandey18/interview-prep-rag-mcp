# tests/conftest.py — isolated fixtures: tmp SQLite + Chroma dirs, fake embeddings, no Gemini key.
import pytest
from app.core import rag, storage
from app.core.config import settings
from app.main import app
from fastapi.testclient import TestClient
from langchain_core.documents import Document

SEED_TEXT = (
    "Customer support triage escalates to a human when sentiment is negative. "
    "The graph uses interrupt_before on the human_handoff node and resumes via the API."
)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_file = tmp_path / "history.db"
    monkeypatch.setattr(storage, "DB_PATH", db_file)
    monkeypatch.setattr(settings, "db_path", str(db_file))
    monkeypatch.setattr(settings, "chroma_dir", str(tmp_path / "chroma"))
    monkeypatch.setattr(settings, "embedding_provider", "fake")
    monkeypatch.setattr(settings, "google_api_key", "")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    storage.init_db()
    rag.ingest_documents(
        [
            Document(
                page_content=SEED_TEXT,
                metadata={"source": "study-notes.md", "project": "corpus"},
            )
        ],
        rebuild=True,
    )
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client
