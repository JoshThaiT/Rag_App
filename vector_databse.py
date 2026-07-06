from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

class QdrantStorage:
    def __init__(self, url='http://localhost:6333', collection_name='docs', dim=768, recreate=False): #dim should match the embedding dimension of the model you are using
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection_name
        # Pass recreate=True after switching embedding models to drop the old
        # vectors and rebuild the collection from scratch.
        if recreate and self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
            )
    def upsert(self, ids, vectors, payloads):
        points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
        self.client.upsert(self.collection, points)

    def search(self, query_vector, top_k: int=5):
        search_result = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            with_payload=True,
            limit=top_k
        ).points
        contexts=[]
        sources=set()

        for r in search_result:
            payload = getattr(r, 'payload', None) or {}
            text = payload.get('text', '')
            source = payload.get('source', '')
            if text:
                contexts.append(text)
                sources.add (source)
        return {"contexts": contexts, "sources": list(sources)}