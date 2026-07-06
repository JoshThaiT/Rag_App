"""RAG query service.

A small FastAPI app that answers questions grounded in the ingested manual:
embed the question -> search Qdrant for relevant chunks -> ask a local Ollama
model to answer using that context.

Build the vector DB first with `python ingest.py <pdf>`, then run this service:
    uvicorn main:app --reload --port 8000

Query it:
    POST /ask   {"question": "How do I torque the hub bolts?", "top_k": 5}
"""

import re

import ollama
from fastapi import FastAPI
from pydantic import BaseModel

from data_loader import embed_query_ollama
from vector_databse import QdrantStorage
from custom_types import RAGQueryResult

# Local Ollama model used to answer queries. Pull it first: `ollama pull granite4.1:3b`
LLM_MODEL = "granite4.1:3b"

SYSTEM_PROMPT = (
    "You answer questions based on the provided context. "
    "If you don't know the answer, say you don't know. "
    "Always use the provided context to answer. "
    "Each context chunk starts with a [SECTION | Page X] header; cite the "
    "section and manual page for any instruction you give."
)

app = FastAPI(title="RAG Propellers")


class AskRequest(BaseModel):
    question: str
    top_k: int = 5


def _build_prompt(question: str, contexts: list[str]) -> str:
    context_block = "\n\n".join(f"- {c}" for c in contexts)
    return (
        "Use the following context to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer concisely using the context above."
    )


def _answer(question: str, contexts: list[str]) -> str:
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_prompt(question, contexts)},
        ],
        options={"temperature": 0.2, "num_predict": 1000},
    )
    text = response["message"]["content"]
    # Harmless safeguard: strip any <think>...</think> block (only reasoning
    # models emit these; granite4.1 does not, so this is a no-op for it).
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=RAGQueryResult)
def ask(req: AskRequest) -> RAGQueryResult:
    # 1. Embed the question ('search_query' prefix - nomic-embed is asymmetric)
    #    and retrieve the most relevant chunks from Qdrant.
    query_vector = embed_query_ollama(req.question)
    found = QdrantStorage().search(query_vector, req.top_k)
    contexts, sources = found["contexts"], found["sources"]

    # 2. Ask the local LLM, grounded in the retrieved context.
    answer = _answer(req.question, contexts)

    return RAGQueryResult(answer=answer, sources=sources, num_contexts=len(contexts))
