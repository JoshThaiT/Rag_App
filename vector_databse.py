"""Qdrant storage layer.

Connection settings come from .env (QDRANT_URL, QDRANT_COLLECTION) so the same
code runs on the host (localhost) and inside Docker (http://qdrant:6333).
"""

import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client import models as qm

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("QDRANT_COLLECTION", "manuals")


class QdrantStorage:
    def __init__(self, dim: int | None = None, recreate: bool = False):
        self.client = QdrantClient(url=QDRANT_URL, timeout=30)
        self.collection = COLLECTION
        if recreate and self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        if dim is not None and not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
            )

    def upsert(self, ids: list[str], vectors: list[list[float]], payloads: list[dict]) -> None:
        self.client.upsert(
            self.collection,
            points=qm.Batch(ids=ids, vectors=vectors, payloads=payloads),
        )

    def search(
        self,
        vector: list[float],
        top_k: int = 5,
        content_type: str | None = None,
    ) -> dict:
        """Vector search with an optional content_type filter.

        content_type: 'procedure' | 'parts_list' | 'table' | 'description'

        Note: there is deliberately NO hard 'model' filter here. ~40% of chunks
        name no model (general procedures) and the manual uses '( )' wildcard
        designations, so a MatchValue filter would wrongly drop applicable
        content. Model applicability is reranked in Python by the /ask handler
        (see main.py) after over-fetching.
        """
        must = []
        if content_type:
            must.append(qm.FieldCondition(key="content_type", match=qm.MatchValue(value=content_type)))
        query_filter = qm.Filter(must=must) if must else None

        hits = self.client.query_points(
            self.collection,
            query=vector,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        ).points
        return {
            "contexts": [h.payload.get("text", "") for h in hits],
            "sources": [h.payload.get("source", "") for h in hits],
            "payloads": [h.payload for h in hits],
        }

    def get_by_ids(self, ids: list[str]) -> dict[str, dict]:
        """Fetch payloads by point ID (used for prev/next neighbor expansion)."""
        if not ids:
            return {}
        records = self.client.retrieve(self.collection, ids=ids, with_payload=True)
        return {str(r.id): r.payload for r in records}

    def delete_by_source(self, source_id: str) -> None:
        """Remove all points for one document before re-ingesting it. Needed
        because deterministic UUIDs only overwrite by index: a revised doc
        with fewer chunks would otherwise leave stale chunks behind."""
        self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(must=[
                    qm.FieldCondition(key="source_id", match=qm.MatchValue(value=source_id)),
                ])
            ),
        )

    def ping(self) -> bool:
        return self.client.collection_exists(self.collection)
