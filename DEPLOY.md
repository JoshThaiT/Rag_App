# Deployment — RAG Propellers on a single Windows machine serving the LAN

## One-time setup

**1. Prerequisites**

- Docker Desktop installed and set to start at login (Settings → General → "Start Docker Desktop when you sign in").
- Ollama for Windows installed (its tray app auto-starts) with models pulled:

```
ollama pull nomic-embed-text
ollama pull granite4.1:3b
```

**2. Configure**

```
copy .env.example .env
```

The defaults are correct for this setup — edit only if you change ports or models.

**3. Start the stack**

```
docker compose up -d --build
```

This starts Qdrant (vector DB, persistent volume) and the API + UI on port 8000. Both restart automatically after reboots as long as Docker Desktop starts at login.

**4. Ingest the manual** (on the host, once)

```
pip install -r requirements.txt
python ingest.py 113B-0000-A.pdf --source-id 113B --recreate
```

**5. Open the machine to the LAN**

Run in an elevated (Administrator) prompt:

```
netsh advfirewall firewall add rule name="RAG Propellers" dir=in action=allow protocol=TCP localport=8000
```

Prevent the machine from sleeping (a sleeping server answers no questions):

```
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```

Give the machine a fixed address: either reserve its IP in your router (preferred) or set a static IP in Windows network settings. Find the current one with `ipconfig` (IPv4 Address).

**6. Verify**

- `http://localhost:8000/health` should return `"status": "ok"` for api, ollama, and qdrant.
- From another machine on the network: `http://<machine-ip>:8000` — the technician UI should load and answer a test question, with sources shown.

## Technicians use it at

```
http://<machine-ip>:8000
```

They can optionally filter by propeller model (e.g. `HC-C2YF-1`) and content type (procedure / torque tables / parts list).

## When Hartzell issues a new manual revision

1. Replace the PDF in this folder with the new revision.
2. Re-ingest: `python ingest.py <new-pdf> --source-id 113B --recreate`
3. Confirm the UI header shows the new revision number after a query.

The PDF is the source of truth — re-ingesting **is** the backup/restore procedure (takes minutes). The only thing to back up otherwise is `logs/queries.jsonl` (the audit log of every question and answer).

## Troubleshooting

| Symptom | Fix |
|---|---|
| `/health` shows ollama unreachable | Start Ollama (tray icon), check `OLLAMA_URL` |
| `/health` shows qdrant "collection missing" | Run ingest.py (step 4) |
| UI reachable locally but not from other machines | Firewall rule (step 5), machine asleep, or IP changed |
| Answers are slow | First query after idle loads the model into memory; subsequent ones are faster. Persistent slowness → smaller `top_k` or a GPU |
| Switching embedding models | Update `.env`, re-ingest with `--recreate` (old vectors are incompatible) |

## Operational notes

- Every Q&A is logged to `logs/queries.jsonl` (question, answer, sources, latency). Review it occasionally to spot questions the system answers badly.
- The UI footer reminds techs to verify against the manual — keep it. The system is an index into the manual, not a replacement for it.
