"""RAG query service.

A FastAPI app that answers questions grounded in the ingested manual:
embed the question -> search Qdrant for relevant chunks (with optional
metadata filters) -> expand neighbor chunks -> ask a local Ollama model
to answer using that context.

The UI asks for the propeller model once per device; every question is then
scoped to that model until the technician changes it.

Build the vector DB first with `python ingest.py <pdf>`, then run:
    uvicorn main:app --host 0.0.0.0 --port 8000
or via Docker: docker compose up -d --build

Endpoints:
    GET  /          tech-facing UI (static/index.html)
    GET  /models    distinct propeller models found in the ingested manual
    POST /ask       {"question": "...", "top_k": 5, "model": "HC-C2YF-1", "content_type": "procedure"}
    GET  /health    liveness of the API and its dependencies (Ollama, Qdrant)
"""

import json
import logging
import os
import re
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

import tempfile

import ollama
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel

from data_loader import embed_query_ollama, EMBED_MODEL, OLLAMA_URL
from vector_databse import QdrantStorage, QDRANT_URL
from custom_types import RAGQueryResult

load_dotenv()

# Local Ollama model used to answer queries. Pull it first: `ollama pull granite4.1:3b`
LLM_MODEL = os.getenv("LLM_MODEL", "granite4.1:3b")

# Wall-clock cap on Ollama calls so a wedged model can't tie up a worker forever.
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))

log = logging.getLogger("uvicorn.error")

SYSTEM_PROMPT = (
    "You answer questions for aircraft maintenance technicians based on the "
    "provided manual context. If the context does not contain the answer, say "
    "you don't know - never guess values, torques, limits, or part numbers. "
    "Each context chunk starts with a [SECTION | Page X] header; cite the "
    "section and manual page for any instruction you give. If the context "
    "contains WARNING or CAUTION text relevant to the question, repeat it "
    "prominently at the start of your answer. The context may include both "
    "the overhaul manual and service letters (sources starting with HC-SL-). "
    "Service letters are issued after the manual and take precedence: if a "
    "service letter conflicts with the manual, follow the service letter and "
    "explicitly note the supersession."
)

_llm = ollama.Client(host=OLLAMA_URL, timeout=OLLAMA_TIMEOUT)


# ---------------------------------------------------------------------------
# Shared Qdrant handle. QdrantClient connects lazily (construction opens no
# socket), so a single module-level store is safe to build up front and reuse
# across requests instead of paying a new client per /ask, /models and /health.
# ---------------------------------------------------------------------------
_store: QdrantStorage | None = None


def get_store() -> QdrantStorage:
    global _store
    if _store is None:
        _store = QdrantStorage()
    return _store

# ---------------------------------------------------------------------------
# Query audit log: one JSON line per question, in logs/queries.jsonl
# ---------------------------------------------------------------------------
LOG_DIR = Path(os.getenv("LOG_DIR", "logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)
_query_log = logging.getLogger("queries")
_query_log.setLevel(logging.INFO)
if not _query_log.handlers:
    # Rotate so the audit trail can't grow without bound. Keeps ~50 MB total
    # (5 x 10 MB); the current file stays queries.jsonl, older ones get a
    # .1/.2/... suffix. Back these up if long-term retention matters.
    _handler = RotatingFileHandler(
        LOG_DIR / "queries.jsonl", maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _query_log.addHandler(_handler)

app = FastAPI(title="RAG Propellers")


class AskRequest(BaseModel):
    question: str
    top_k: int = 5
    model: str | None = None          # e.g. "HC-C2YF-1B(L)" - scope answers to this propeller
    content_type: str | None = None   # 'procedure' | 'parts_list' | 'table' | 'description'
    expand_neighbors: bool = True     # pull prev/next chunks of the top hits into context


# ---------------------------------------------------------------------------
# Model applicability
#
# A hard Qdrant filter on 'models' would be wrong: ~40% of chunks mention no
# model at all (general procedures that apply to every propeller), and the
# manual uses placeholder designations like "( )HC-( )2Y( )-1( )" where ( )
# is a wildcard position. So instead we over-fetch and rerank in Python:
# a chunk is applicable if it names no models, names a matching concrete
# model, or has a placeholder pattern the technician's model satisfies.
# ---------------------------------------------------------------------------

def _placeholder_to_regex(designation: str) -> re.Pattern:
    """'()HC-()2Y()-1()' -> regex; '()' is a wildcard, '(A,B)' alternatives,
    '(B)' an optional suffix letter."""
    out = []
    for token in re.split(r'(\([A-Z0-9,]*\))', designation):
        if token.startswith('(') and token.endswith(')'):
            inner = token[1:-1]
            if not inner:
                out.append('[A-Z0-9]*')
            elif ',' in inner:
                out.append('(?:' + '|'.join(re.escape(x) for x in inner.split(',')) + ')')
            else:
                out.append('(?:' + re.escape(inner) + ')?')
        else:
            out.append(re.escape(token))
    return re.compile(''.join(out))


def _model_matches(user_model: str, chunk_model: str) -> bool:
    u = user_model.upper().replace(' ', '')
    m = chunk_model.upper().replace(' ', '')
    if '(' in m:
        return bool(_placeholder_to_regex(m).fullmatch(u))
    return m.startswith(u) or u.startswith(m)


def _chunk_applies(user_model: str, payload: dict) -> bool:
    chunk_models = payload.get("models") or []
    if not chunk_models:
        return True  # no model mentioned -> general content, applies to all
    return any(_model_matches(user_model, m) for m in chunk_models)


def _build_prompt(question: str, contexts: list[str], model: str | None) -> str:
    context_block = "\n\n".join(f"- {c}" for c in contexts)
    model_line = f"The technician is working on propeller model {model}.\n\n" if model else ""
    return (
        f"{model_line}"
        "Use the following context from the maintenance manual to answer the question.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        "Answer concisely using the context above, citing section and page."
    )


def _answer(question: str, contexts: list[str], model: str | None) -> str:
    response = _llm.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _build_prompt(question, contexts, model)},
        ],
        options={"temperature": 0.2, "num_predict": 1000},
    )
    text = response["message"]["content"]
    # Harmless safeguard: strip any <think>...</think> block (only reasoning
    # models emit these; granite4.1 does not, so this is a no-op for it).
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _expand_neighbors(store: QdrantStorage, payloads: list[dict], limit: int = 4) -> list[dict]:
    """Fetch prev/next chunks of the top hits so procedures aren't cut off
    mid-step. Returns extra payloads, deduplicated against the hits."""
    seen_texts = {p.get("text") for p in payloads}
    neighbor_ids: list[str] = []
    for p in payloads[:2]:  # only expand around the best hits
        for key in ("prev_id", "next_id"):
            nid = p.get(key)
            if nid:
                neighbor_ids.append(nid)
    extras = []
    for payload in store.get_by_ids(neighbor_ids[:limit]).values():
        if payload.get("text") not in seen_texts:
            extras.append(payload)
            seen_texts.add(payload.get("text"))
    return extras


@app.get("/")
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


# Distinct-models list backs a UI dropdown and only changes on re-ingest, so a
# short TTL cache keeps a full collection scroll off the hot path.
_MODELS_TTL = float(os.getenv("MODELS_CACHE_TTL", "60"))
_models_cache: tuple[float, list[str]] | None = None


@app.get("/models")
def models() -> dict:
    """Distinct concrete propeller models in the ingested manual (for the
    model picker). Placeholder designations like '()HC-()2Y()-1()' are
    excluded - technicians pick a real model."""
    global _models_cache
    if _models_cache and time.time() - _models_cache[0] < _MODELS_TTL:
        return {"models": _models_cache[1]}
    try:
        store = get_store()
        found: set[str] = set()
        offset = None
        while True:
            points, offset = store.client.scroll(
                store.collection, limit=500, offset=offset,
                with_payload=["models"], with_vectors=False,
            )
            for p in points:
                for m in (p.payload or {}).get("models", []):
                    if '()' not in m:
                        found.add(m)
            if offset is None:
                break
        result = sorted(found)
        _models_cache = (time.time(), result)
        return {"models": result}
    except Exception:
        log.exception("Qdrant scroll for /models failed (QDRANT_URL=%s)", QDRANT_URL)
        raise HTTPException(503, detail="Vector database is unavailable.")


@app.post("/transcribe")
async def transcribe(audio: UploadFile) -> dict:
    """Local Whisper speech-to-text. Accepts any browser-recorded audio blob
    (webm/opus etc.). First request loads (and on first run downloads) the
    Whisper model, so it can take a while - subsequent requests are fast."""
    from whisper_stt import transcribe_file
    data = await audio.read()
    if not data:
        raise HTTPException(400, detail="Empty audio upload.")
    suffix = Path(audio.filename or "clip.webm").suffix or ".webm"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        # faster-whisper is a blocking CPU/C call; keep it off the event loop
        # so one dictation doesn't stall every other in-flight request.
        result = await run_in_threadpool(transcribe_file, tmp_path)
    except Exception:
        log.exception("Transcription failed")
        raise HTTPException(503, detail="Transcription failed.")
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return result


@app.get("/health")
def health() -> dict:
    status = {"api": "ok", "ollama": "ok", "qdrant": "ok"}
    try:
        _llm.list()
    except Exception:
        status["ollama"] = "unreachable"
    try:
        if not get_store().ping():
            status["qdrant"] = "collection missing - run ingest.py"
    except Exception:
        status["qdrant"] = "unreachable"
    try:
        import faster_whisper  # noqa: F401
        status["whisper"] = "ok (model loads on first dictation)"
    except Exception as exc:
        status["whisper"] = f"NOT INSTALLED - rebuild/reinstall deps ({exc})"
    status["status"] = "ok" if all(str(v).startswith("ok") or k == "status" for k, v in status.items()) else "degraded"
    return status


@app.post("/ask", response_model=RAGQueryResult)
def ask(req: AskRequest) -> RAGQueryResult:
    started = time.time()

    # 1. Embed the question ('search_query' prefix - nomic-embed is asymmetric).
    try:
        query_vector = embed_query_ollama(req.question)
    except Exception:
        log.exception("Embedding failed (OLLAMA_URL=%s)", OLLAMA_URL)
        raise HTTPException(503, detail="Embedding service is unavailable.")

    # 2. Retrieve relevant chunks. When a model is set, over-fetch and rerank
    #    by applicability instead of hard-filtering (see note above).
    fetch_k = req.top_k * 3 if req.model else req.top_k
    try:
        store = get_store()
        found = store.search(query_vector, top_k=fetch_k, content_type=req.content_type)
    except Exception:
        log.exception("Qdrant search failed (QDRANT_URL=%s)", QDRANT_URL)
        raise HTTPException(503, detail="Vector database is unavailable.")

    payloads = found["payloads"]
    if not payloads:
        raise HTTPException(404, detail="No matching content found - has the manual been ingested?")

    if req.model:
        applicable = [p for p in payloads if _chunk_applies(req.model, p)]
        # Fall back to the unfiltered hits rather than answering from nothing.
        payloads = (applicable or payloads)[:req.top_k]
    else:
        payloads = payloads[:req.top_k]

    # 3. Expand prev/next neighbors of the top hits so steps aren't cut off.
    if req.expand_neighbors:
        try:
            payloads = payloads + _expand_neighbors(store, payloads)
        except Exception:
            pass  # neighbor expansion is best-effort

    contexts = [p.get("text", "") for p in payloads]
    sources = list(dict.fromkeys(p.get("source", "") for p in payloads))

    # 4. Ask the local LLM, grounded in the retrieved context.
    try:
        answer = _answer(req.question, contexts, req.model)
    except Exception:
        log.exception("Answer model failed (OLLAMA_URL=%s)", OLLAMA_URL)
        raise HTTPException(503, detail="Answer model is unavailable.")

    result = RAGQueryResult(
        answer=answer,
        sources=sources,
        num_contexts=len(contexts),
        manual_revision=payloads[0].get("manual_revision"),
        has_warning=any(p.get("has_warning") for p in payloads),
    )

    # 5. Audit log (aviation maintenance: keep a record of what the system said).
    _query_log.info(json.dumps({
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "question": req.question,
        "filters": {"model": req.model, "content_type": req.content_type},
        "answer": answer,
        "sources": sources,
        "latency_s": round(time.time() - started, 2),
        "llm": LLM_MODEL,
        "embed": EMBED_MODEL,
    }, ensure_ascii=False))

    return result
