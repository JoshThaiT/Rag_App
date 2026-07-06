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
from datetime import date

from data_loader import load_and_chunk_pdf, embed_texts_ollama, EMBED_DIM, EMBED_MODEL
from vector_databse import QdrantStorage


def make_ids(source_id: str, n: int) -> list[str]:
    """Deterministic UUIDs so re-ingesting the same source overwrites instead
    of duplicating."""
    return [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(n)]


def build_payloads(chunks: list[dict], ids: list[str], source_id: str) -> list[dict]:
    """Shared payload builder for the manual and service letters."""
    ingested_at = date.today().isoformat()
    payloads = []
    for i, c in enumerate(chunks):
        # Neighbor IDs (within the same section) let the app expand context
        # around a hit at query time: retrieve chunk +/- 1.
        prev_id = ids[i - 1] if i > 0 and chunks[i - 1]["section"] == c["section"] else None
        next_id = ids[i + 1] if i < len(chunks) - 1 and chunks[i + 1]["section"] == c["section"] else None
        payloads.append({
            "source": f"{source_id} | {c['section']} | Page {c['page_label']}",
            "source_id": source_id,                 # enables delete_by_source on re-ingest
            "doc_type": c.get("doc_type", "manual"),
            "text": c["text"],
            "section": c["section"],
            "content_type": c["content_type"],      # filter/downweight 'parts_list'
            "page_label": c["page_label"],
            "pdf_pages": list(c["pdf_pages"]),
            "page_revisions": c["page_revisions"],
            "models": c["models"],                  # filter by technician's prop model
            "refs": c["refs"],                      # figures/tables to surface later
            "tools": c["tools"],                    # special tooling, e.g. ['TE24']
            "consumables": c["consumables"],        # materials, e.g. ['CM12']
            "has_warning": c["has_warning"],
            "prev_id": prev_id,
            "next_id": next_id,
            "manual_revision": c["manual_revision"],
            "sl_number": c.get("sl_number"),
            "sl_title": c.get("sl_title"),
            "sl_revision": c.get("sl_revision"),
            "sl_date": c.get("sl_date"),
            "embed_model": EMBED_MODEL,
            "ingested_at": ingested_at,
        })
    return payloads


def ingest(pdf_path: str, source_id: str | None = None, recreate: bool = False) -> int:
    """Build (or rebuild) the vector DB from a single PDF. Returns chunk count."""
    source_id = source_id or pdf_path

    print(f"Loading and chunking: {pdf_path}")
    chunks = load_and_chunk_pdf(pdf_path)  # list of dicts with text + metadata
    if not chunks:
        raise SystemExit("No text chunks were produced - is the PDF text-based (not scanned)?")
    print(f"  -> {len(chunks)} chunks")

    print("Embedding chunks (this can take a few minutes on CPU)...")
    vectors = embed_texts_ollama([c["text"] for c in chunks])

    print("Upserting to Qdrant...")
    store = QdrantStorage(dim=EMBED_DIM, recreate=recreate)
    ids = make_ids(source_id, len(chunks))
    payloads = build_payloads(chunks, ids, source_id)
    if not recreate:
        store.delete_by_source(source_id)  # remove stale chunks from earlier ingests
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
