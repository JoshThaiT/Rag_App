"""One-off ingestion script for the RAG vector database.

Loads a PDF, splits it into chunks, embeds each chunk with the local Ollama
embedding model, and upserts the vectors into Qdrant. Run this once to build the
database; re-run with --recreate whenever the source manual changes.

Usage:
    python ingest.py <path-to-pdf>
    python ingest.py 113B-0000-A.pdf --source-id propeller-manual --recreate

Prerequisites (must be running):
    - Ollama (with the embedding model pulled)
    - Qdrant (e.g. the Docker container on localhost:6333)
"""

import argparse
import uuid

from data_loader import load_and_chunk_pdf, embed_texts_ollama, EMBED_DIM
from vector_databse import QdrantStorage


def ingest(pdf_path: str, source_id: str | None = None, recreate: bool = False) -> int:
    """Build (or rebuild) the vector DB from a single PDF. Returns chunk count."""
    source_id = source_id or pdf_path

    print(f"Loading and chunking: {pdf_path}")
    chunks = load_and_chunk_pdf(pdf_path)
    if not chunks:
        raise SystemExit("No text chunks were produced - is the PDF text-based (not scanned)?")
    print(f"  -> {len(chunks)} chunks")

    print("Embedding chunks (this can take a few minutes on CPU)...")
    vectors = embed_texts_ollama(chunks)

    print("Upserting to Qdrant...")
    store = QdrantStorage(dim=EMBED_DIM, recreate=recreate)
    # Deterministic UUIDs so re-ingesting the same source overwrites instead of duplicating.
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
    payloads = [{"source": source_id, "text": chunks[i]} for i in range(len(chunks))]
    store.upsert(ids, vectors, payloads)

    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a PDF into the Qdrant vector database.")
    parser.add_argument("pdf_path", help="Path to the PDF file to ingest.")
    parser.add_argument("--source-id", default=None,
                        help="Identifier stored with each chunk (defaults to the pdf path).")
    parser.add_argument("--recreate", action="store_true",
                        help="Drop and rebuild the collection first (use when switching embedding models).")
    args = parser.parse_args()

    count = ingest(args.pdf_path, args.source_id, args.recreate)
    print(f"Done. Ingested {count} chunks into Qdrant.")


if __name__ == "__main__":
    main()
