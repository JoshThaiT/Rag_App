# Hands-free acceptance test (run on a real shop device)

What changed in `static/index.html` and why it should fix "not picking it up / never submits":

1. **VAD rewrite** — the old code averaged the first 400 ms as the "noise baseline"; if you were already talking, your own voice became the baseline and speech was never detected. Now an adaptive noise floor tracks quiet passages only (rises slowly, falls fast, capped), with an absolute minimum threshold.
2. **`AudioContext.resume()`** — on mic re-arm (no user gesture) Chrome creates the audio context suspended, so the old VAD read pure silence forever. Now resumed explicitly.
3. **Direct submission** — after transcription, submission is scheduled with an explicit 2.5 s countdown timer instead of relying on the background polling watcher. Editing the box cancels it. The watcher now only backs up external dictation tools (Wispr Flow) and is skipped whenever the mic pipeline is active, so it cannot double-submit.
4. **Toggle starts listening** — switching hands-free ON now starts recording immediately (that click is the user gesture browsers require).
5. **Chunked TTS** — Chrome silently kills utterances longer than ~15 s; answers are now spoken in sentence chunks, and the mic re-arms only after the last chunk ends (or errors), with a 300 ms gap and `speaking` guard so the mic never records the TTS voice.
6. **Loop resilience** — empty/failed transcriptions re-arm the mic instead of killing the loop.
7. **Live level meter** — a green bar next to Ask shows mic level vs. the red speech threshold while recording. If you talk and the bar doesn't cross the red line, the problem is mic input (device/permission/gain), not the app.

## Checklist

Precondition: mic works on this device/origin (localhost, HTTPS, or the Chrome flag per DEPLOY.md). Restart the stack so the new index.html is served; hard-refresh (Ctrl+Shift+R).

| # | Step | Expected |
|---|---|---|
| 1 | Toggle "Hands-free (voice)" ON | Mic button pulses immediately; "listening… (speak now)"; meter visible |
| 2 | Speak a question, starting **immediately** (no pause first) | Meter bar crosses the red line while you talk; recording stops ~1.7 s after you go quiet |
| 3 | Wait | Transcript appears in the box; "submitting in 2.5s…"; it submits by itself |
| 4 | Answer returns | Answer is read aloud in full (even long answers); mic re-arms after speech ends |
| 5 | Ask a second question without touching anything | Loop works hands-free end-to-end |
| 6 | During the countdown, click into the box and type a character | Auto-submit cancelled |
| 7 | While the answer is being read, say nothing | Mic is NOT recording during TTS (button not pulsing) |
| 8 | Say "stop" while it's talking | Speech stops, mic re-arms |
| 9 | Say "change model" | Model gate returns, asks "Which propeller…", mic re-arms on the model field |
| 10 | Stay silent after re-arm for ~8 s | "heard nothing - listening again…" and it retries (loop doesn't die) |
| 11 | Toggle hands-free OFF | Recording and speech stop; no auto-submit |

If step 2 fails (bar never crosses the line): the mic signal is too quiet — check Windows mic level/boost, or lower `ABS_MIN_THRESHOLD` (0.010) in index.html.

## Accuracy eval (definition of done: ≥ 90%)

With the stack running and the manual + service letters ingested:

```
python eval/eval.py                          # localhost
python eval/eval.py --url http://<ip>:8000   # from another machine
```

25 questions (23 facts verified against the manual text, 2 refusal traps that fail if the model invents engine values). Prints PASS/FAIL per item with what was missing, writes `eval/results_<timestamp>.json`, exit code 0 only at ≥ 90%.
