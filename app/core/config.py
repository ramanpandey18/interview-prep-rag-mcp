import os
from pathlib import Path

from pydantic_settings import BaseSettings

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)


class Settings(BaseSettings):
    google_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    # Explicit model required by langchain-google-genai; override via GEMINI_EMBED_MODEL.
    # TODO(migrate by early 2028): gemini-embedding-001 shutdown earliest 2028-05-14;
    # switch to gemini-embedding-2 and fully re-ingest (vectors are model-specific).
    gemini_embed_model: str = "gemini-embedding-001"
    # "auto" = Gemini if a key is set, else deterministic fake embeddings (mock/offline).
    embedding_provider: str = "auto"
    db_path: str = str(DATA_DIR / "history.db")
    chroma_dir: str = str(DATA_DIR / "chroma")
    collection_name: str = "interview_docs"
    corpus_dir: str = str(BASE_DIR / "corpus")
    chunk_size: int = 800
    chunk_overlap: int = 120
    default_top_k: int = 4
    # Gemini free tier: 100 embed items/min — pace ingest batches under it.
    embed_batch_size: int = 90
    embed_batch_pause_seconds: float = 62.0
    # MCP server (Part 2) — streamable HTTP transport.
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8765
    # Optional full client URL override (Docker Compose service DNS / K8s service name).
    mcp_url_override: str = ""
    # Parent dir holding sibling repos (local: BASE_DIR.parent; Docker Compose: /ai-projects via mounts).
    projects_dir: str = ""

    @property
    def projects_root(self) -> Path:
        return Path(self.projects_dir) if self.projects_dir else BASE_DIR.parent

    @property
    def mcp_url(self) -> str:
        return self.mcp_url_override or f"http://{self.mcp_host}:{self.mcp_port}/mcp"

    class Config:
        env_file = str(BASE_DIR / ".env")
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
if settings.google_api_key:
    os.environ["GOOGLE_API_KEY"] = settings.google_api_key
elif os.getenv("GOOGLE_API_KEY"):
    settings.google_api_key = os.getenv("GOOGLE_API_KEY", "")


def has_gemini_key() -> bool:
    return bool(settings.google_api_key and settings.google_api_key != "your_gemini_api_key_here")


def effective_embedding_provider() -> str:
    provider = settings.embedding_provider.lower()
    if provider == "fake":
        return "fake"
    if provider == "gemini":
        return "gemini"
    return "gemini" if has_gemini_key() else "fake"
