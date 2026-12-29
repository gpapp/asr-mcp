# Development & operations

Operational reference for working in this repo. For build/image details see
[build.md](build.md). For subsystem behavior read the topic doc named in
[../AGENTS.md](../AGENTS.md).

## Dev commands

```powershell
# Setup
cp .env.example .env
# Edit .env: set TRANSCRIBE_SESSION_SECRET and TRANSCRIBE_HTPASSWD_PATH

# Infra (build + run)
docker compose up -d --build

# Rebuild image only (after Dockerfile/requirements changes)
docker compose build asr-mcp

# Local dev (CUDA GPU required)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m asr_mcp.server
```

## Code quality

After completing any code changes:

1. Run `python -m py_compile <file.py>` to verify syntax.
2. Run `python -m pytest tests/ -q` — pure-python unit tests (uncertainty policy, attribution, turn detector, streaming handler, segment_ops). The `test_result_merge.py`, `test_clustering_linkage.py` and `test_second_pass_claim.py` modules `importorskip` torch/sklearn and are skipped outside the container; run them with `docker compose exec -T asr-mcp python3 -m pytest tests/ -q` after a rebuild. **Always run test suites through a subagent** (delegate the `docker compose cp` + `pytest` invocation to a `general` subagent), never inline in the main conversation — the suite output is long and running two suites concurrently OOM-kills the container.
3. For threshold work, **cache the per-window embeddings** and sweep offline — see lesson 33.
4. If running in Docker, rebuild: `docker compose up -d --build asr-mcp`.
5. Run `git diff --check` after documentation or code edits.
6. **A test fixture must PIN every `Settings` field the assertion depends on.** `Settings()` reads the environment, so a fixture that only overrides what it is testing inherits `TRANSCRIBE_PREFIX`, `TRANSCRIBE_EXTERNAL_URL`, `TRANSCRIBE_HTPASSWD_PATH`… from the running deployment. This has produced real wrong-result runs (admin table showing a live `memories` account; Google redirect URI carrying `/asr-mcp/asr-mcp`; confirmation link addressed to `mcp.itworks.hu`). A test that passes locally and fails in the image is a fixture bug, not a flake.
7. **Assert a URL whole, never by substring.** `".../asr-mcp" in body` is satisfied by `.../asr-mcp/asr-mcp/api/auth/verify`.

## Known Issues

- **Shared GPU**: arena caps come from the card's *total* size, so another workload on the same device can leave too little free and cuBLAS fails at `cublasCreate()` (lesson 44). Services now fall back to CPU rather than dying, but that is slow — free the VRAM for real throughput
- **CUDA OOM on large files**: arena caps + per-run shrinkage + reload-fresh-arena + CPU fallback now recover automatically (window may be slow on CPU, but no silent holes); reduce max_audio_duration_sec if still OOM
- **No CUDA available**: Server starts but models fail to load; API returns errors for ASR operations
- **SQLite locking**: Concurrent writes may fail under heavy load; WAL mode recommended for production
- **ffmpeg required**: Audio format conversion requires ffmpeg installed in Docker image

## Historical notes (no longer true — kept so they are not re-introduced)

These were once accurate and shaped the code. They are archived rather than
deleted because each one explains a decision a reader would otherwise re-litigate.

- **Lesson 2, "pass the session through every call site"** — superseded by
  lesson 26. The current rule is the opposite: never pin a copy of
  `state.*_session`, resolve it at call time (`VoiceprintService._emb_session`).
  Threading a session through call sites was the old fix for the same
  `'NoneType' has no attribute get_inputs` failure that pinning reintroduced.
- **`merge_similar_speakers` / `close_match_threshold`** — the function is
  defined in `diarization/clustering.py` and the key in `thresholds.json`, and
  **neither is called**. Do not treat them as pipeline steps (step 5 uses
  `AgglomerativeClustering` directly). They are leftovers from an earlier
  post-clustering merge pass; the greedy merge in step 5 replaced them.
- **`sessions/manager.py` (`SessionManager`)** — constructed and `initialize()`d
  in `server.py` lifespan, but nothing reads it. The `sessions` table and this
  module are the pre-`transcripts` design; the web UI's History tab is backed by
  `transcripts`, not `sessions`. Remove the module and the lifespan call
  together if you touch it.
- **`POST /api/asr/stream`** — a 501 stub that predates the WebSocket endpoint
  and still points clients at `/ws/stream`. Kept only so old clients get a
  useful error instead of a 404.
- **`/api/mcp/*`** — mounted and reachable, but the tools are not wired to the
  transcription path. Present, not exercised.
