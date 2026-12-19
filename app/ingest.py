"""CLI: python -m app.ingest  — (re)build the Chroma index from the corpus."""
from app.core import rag


def main():
    stats = rag.ingest_corpus(rebuild=True)
    print(f"files={stats['files']} chunks={stats['chunks']} embeddings={stats['embedding_provider']}")
    for source in stats["sources"]:
        print(f"  - {source}")


if __name__ == "__main__":
    main()
