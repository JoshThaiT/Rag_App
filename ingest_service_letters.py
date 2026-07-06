"""Ingest Hartzell service letters into the existing vector database.

Run AFTER ingesting the manual (do NOT use --recreate here - that would wipe
the manual). Each letter is stored under its own source_id (e.g.
'HC-SL-61-61Y') and is deleted-then-reinserted on re-ingest, so re-running
after downloading revised letters is safe.

Usage:
    python ingest_service_letters.py                # ingests service_letters/
    python ingest_service_letters.py --folder path/to/letters

SL-Index.pdf is skipped (it's a catalog, not maintenance content).
"""

import argparse
from pathlib import Path

from data_loader import load_and_chunk_service_letter, embed_texts_ollama, EMBED_DIM
from vector_databse import QdrantStorage
from ingest import build_payloads, make_ids


def ingest_service_letters(folder: str) -> tuple[int, int]:
    pdfs = sorted(Path(folder).glob("HC-SL-*.pdf"))
    if not pdfs:
        raise SystemExit(f"No HC-SL-*.pdf files found in {folder!r} - run download_service_letters.py first.")

    store = QdrantStorage(dim=EMBED_DIM)
    total_chunks = 0
    for pdf in pdfs:
        source_id = pdf.stem
        chunks = load_and_chunk_service_letter(str(pdf))
        if not chunks:
            print(f"  SKIP  {source_id}: no text extracted")
            continue
        vectors = embed_texts_ollama([c["text"] for c in chunks])
        ids = make_ids(source_id, len(chunks))
        payloads = build_payloads(chunks, ids, source_id)
        store.delete_by_source(source_id)
        store.upsert(ids, vectors, payloads)
        rev = chunks[0].get("sl_revision")
        print(f"  ok    {source_id}{f' Rev {rev}' if rev else '':10s} -> {len(chunks)} chunks")
        total_chunks += len(chunks)
    return len(pdfs), total_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Hartzell service letters into Qdrant.")
    parser.add_argument("--folder", default="service_letters",
                        help="Folder containing HC-SL-*.pdf files (default: service_letters)")
    args = parser.parse_args()

    n_docs, n_chunks = ingest_service_letters(args.folder)
    print(f"\nDone. Ingested {n_chunks} chunks from {n_docs} service letters.")


if __name__ == "__main__":
    main()
