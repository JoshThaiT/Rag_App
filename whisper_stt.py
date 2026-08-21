"""Local speech-to-text via faster-whisper.

The model is loaded lazily on the first /transcribe request (first run also
downloads it to the local cache). Accuracy on shop jargon comes from an
`initial_prompt` built from the vocabulary actually present in the vector DB:
propeller designations, tool numbers (TE..), consumables (CM..).

Env:
    WHISPER_MODEL   tiny | base | small | medium | large-v3   (default: small)
    WHISPER_DEVICE  cpu | cuda                                 (default: cpu)
"""

import os
import threading
from collections import Counter

from dotenv import load_dotenv

load_dotenv()

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")

_model = None
_model_lock = threading.Lock()

_vocab_prompt: str | None = None
_vocab_lock = threading.Lock()

# Used when Qdrant is unavailable at first transcription.
_FALLBACK_PROMPT = (
    "Hartzell propeller overhaul shop. Terms: Hartzell, propeller, hub, blade, "
    "spinner, preload plate, pitch change rod, torque, overhaul, service letter, "
    "HC-C2YF-1, HC-C2YK-1, HC-C3YF-1R, TE24, TE98, CM12, CM47."
)


def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from faster_whisper import WhisperModel
                compute = "int8" if WHISPER_DEVICE == "cpu" else "float16"
                _model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=compute)
    return _model


def _build_vocab_prompt() -> str:
    """Bias transcription toward the vocabulary in the ingested documents.

    Whisper only attends to the LAST ~224 tokens of the initial_prompt, so this
    is deliberately budgeted: a modest number of the most frequent terms, with
    the highest-value ones (model designations) placed last so they survive
    truncation and sit closest to the audio, where the decoder attends most.
    """
    try:
        from vector_databse import QdrantStorage
        store = QdrantStorage()
        models: Counter = Counter()
        tools: Counter = Counter()
        consumables: Counter = Counter()
        offset = None
        while True:
            points, offset = store.client.scroll(
                store.collection, limit=500, offset=offset,
                with_payload=["models", "tools", "consumables"], with_vectors=False,
            )
            for p in points:
                pl = p.payload or {}
                models.update(m for m in pl.get("models", []) if "()" not in m)
                tools.update(pl.get("tools", []))
                consumables.update(pl.get("consumables", []))
            if offset is None:
                break
        # Counts kept small so the whole prompt stays within Whisper's window.
        # Ordered general -> tools/consumables -> models, since only the tail
        # is guaranteed to be attended to and model names matter most.
        terms = (
            [c for c, _ in consumables.most_common(8)]
            + [t for t, _ in tools.most_common(8)]
            + [m for m, _ in models.most_common(20)]
        )
        if not terms:
            return _FALLBACK_PROMPT
        return (
            "Hartzell propeller overhaul shop. Vocabulary: propeller, hub, blade, "
            "spinner, preload plate, pitch change rod, torque, overhaul, "
            "service letter, " + ", ".join(terms) + "."
        )
    except Exception:
        return _FALLBACK_PROMPT


def get_vocab_prompt(refresh: bool = False) -> str:
    global _vocab_prompt
    if _vocab_prompt is None or refresh:
        with _vocab_lock:
            if _vocab_prompt is None or refresh:
                _vocab_prompt = _build_vocab_prompt()
    return _vocab_prompt


def transcribe_file(path: str) -> dict:
    """Transcribe an audio file (webm/ogg/wav/m4a - anything ffmpeg decodes).
    Returns {'text': ..., 'duration_s': ...}."""
    model = _get_model()
    segments, info = model.transcribe(
        path,
        language="en",
        beam_size=5,
        vad_filter=True,                    # skip leading/trailing shop noise
        initial_prompt=get_vocab_prompt(),
    )
    text = " ".join(seg.text.strip() for seg in segments).strip()
    return {"text": text, "duration_s": round(info.duration, 2)}
