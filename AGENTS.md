# AGENTS.md - ASR MCP Server

## General drivers

- **Read before changing.** Before touching a subsystem, read the relevant docs
  from the map below and follow through to the linked topic/lesson docs. Do not
  guess behavior from names.
- **Prefer built-in tools** over ad-hoc shell scripts/one-liners wherever
  possible; use shell only when a built-in tool cannot do the job.
- **Keep changes consistent** with the surrounding structure, naming, style, and
  patterns. Treat unfamiliar files/changes as potential user work; investigate
  before deleting or overwriting.
- **Evidence before claims.** Verify with the commands/tests the change needs;
  do not claim success without output. Run tests through a subagent (never
  inline) because suites are long and concurrent runs can OOM-kill the container.
- **Safety invariants are load-bearing.** The lesson index records hard-won bugs
  that reappear when violated; read the linked lesson before changing code it
  covers.

## Documentation map (follow through)

AGENTS.md is the index. Specialist/operational detail lives in `docs/` — **read
the relevant doc(s) before changing that subsystem**, and follow links from
those docs when the task needs deeper context.

| When you are changing... | Read first |
|---|---|
| Dockerfile, requirements, image/build, CUDA/ORT packaging | [docs/build.md](docs/build.md) |
| Local dev, tests, quality checks, known issues, historical traps | [docs/development.md](docs/development.md) |
| Auth, identity, registration, admin, API keys, sessions | [docs/architecture.md](docs/architecture.md#auth-flow), [docs/api.md](docs/api.md), [INSTALLATION.md](INSTALLATION.md#authentication) |
| Model loading, GPU/ORT sessions, lifecycle/TTL, backends | [docs/architecture.md](docs/architecture.md#gpu-backend), [docs/architecture.md](docs/architecture.md#model-lifecycle), [docs/processing.md](docs/processing.md#transcription) |
| Diarization, turns, boundaries, ASR windowing, live streaming | [docs/processing.md](docs/processing.md) |
| Voiceprints, snippets, learning, integrity, consolidation | [docs/voiceprints.md](docs/voiceprints.md) |
| Web UI, templates, JS, CSS | [docs/ui.md](docs/ui.md) |
| Routes / request-response behavior | [docs/api.md](docs/api.md) |
| Config/env vars / reverse proxy / deployment | [INSTALLATION.md](INSTALLATION.md) |
| Why a rule exists (evidence/measurements) | [docs/lessons/README.md](docs/lessons/README.md) and the specific lesson file |

## Architecture (drivers)

| Component | Port | Notes |
|-----------|------|-------|
| App | 8087 (Docker), 8080 (internal) | FastAPI + ONNX Runtime CUDA |
| Nginx | /asr-mcp/ | Proxy mount point (trailing slash!) |

Details: [docs/architecture.md](docs/architecture.md). Non-negotiable invariants:

- **Auth order**: session → DB token → static key → 401; static key resolves to
  `user_<sha256(key)[:16]>`, never `default` (`get_current_user` and
  `_websocket_user` share `resolve_api_key_user`).
- **Model load is lazy** (`state.ensure_ready()`); never pin `state.*_session`
  (resolve live). TTL unload never runs during an active job.
- **Diarizer needs VAD+embedding only**; `/diarize*` unloads encoder on purpose.
- **ASR is one whole-file decode** with ≤30s energy-min windows; never swallow a
  window error (lesson 16).
- **Pipeline order matters**: step 9 before step 10; `num_speakers` = hard-k path
  (no greedy merge).
- For voiceprint/diarization/UI work, follow the topic doc — not this summary.

## Project Structure

```
asr-mcp/
├── asr_mcp/
│   ├── server.py              # FastAPI app + lifespan + POST /shutdown (require_admin)
│   ├── api/
│   │   ├── router.py          # Combines sub-routers under /api
│   │   ├── asr_router.py      # POST /asr/diarize, /transcribe, /transcribe/upload (SSE), /live/save, WS /ws/stream
│   │   ├── speaker_router.py  # POST /speaker/register, /identify, GET /list, DELETE /{name}
│   │   ├── voiceprint_router.py # CRUD + upload + merge + rename + rescan
│   │   ├── transcript_router.py # User-scoped transcript CRUD + download
│   │   ├── token_router.py     # GET/POST /token — client API token status + generation
│   │   ├── admin_router.py    # /admin/users list + disable/enable/delete (require_admin)
│   │   ├── auth_router.py     # login/logout/register/verify + Google sign-in
│   │   ├── mcp_router.py      # MCP tools + resources + /call
│   │   ├── schemas.py         # Pydantic request/response models
│   │   ├── security.py        # API key auth + is_admin_user/require_admin + path validation
│   │   ├── auth.py            # htpasswd parse + session auth + require_auth
│   │   ├── exceptions.py      # Custom exceptions + handlers
│   │   └── middleware.py      # Request logging
│   ├── auth/
│   │   ├── passwords.py       # scrypt hash/check + username/email normalisation (stdlib only)
│   │   ├── mailer.py          # smtp_configured + verification_email + send_mail (injectable client)
│   │   ├── store.py           # CredentialStore on the SQLAlchemy DB (accounts, throttle, google identities)
│   │   └── google_auth.py     # OAuth urls/callback + authorization_url/exchange_code/fetch_userinfo
│   ├── core/
│   │   ├── model_state.py     # ModelState, is_gpu_oom, log_gpu_memory, GPU_SHRINK_RUN_OPTIONS, run_embedding
│   │   ├── model_loader.py    # HuggingFace download + ORT session init (CUDA EP, arena caps, _preload_cuda_libs)
│   │   ├── job_state.py       # Active job tracking: start/publish/finish/attach + activity subscribe (import the MODULE)
│   │   └── transcriber.py     # Thin facade: forwards transcribe_audio_sync/mel to state.backend
│   ├── transcribers/
│   │   ├── base.py            # ASRBackend ABC (load/unload/is_loaded/transcribe_audio_sync)
│   │   ├── __init__.py        # BACKENDS_BY_NAME + get_backend(settings) factory
│   │   ├── cohere.py          # CohereBackend: ONNX encoder/decoder (windowed decode, chunking)
│   │   ├── qwen3.py           # Qwen3Backend: Qwen3-ASR via qwen_asr.Qwen3ASRModel (transformers)
│   │   └── whisper.py         # WhisperBackend: faster-whisper/CTranslate2, int8-quantized large-v3-turbo
│   ├── diarization/
│   │   ├── pipeline.py        # Diarizer: 13-step pipeline
│   │   ├── clustering.py      # AgglomerativeClustering, greedy merge, voiceprint matching
│   │   └── segment_ops.py     # Collapse, absorb islands, eliminate ghosts
│   ├── speaker/
│   │   ├── audio.py           # fbank, sliding windows, boundary refinement
│   │   ├── embedding.py       # ONNX embedding, batch embed, pitch, energy
│   │   ├── vad.py             # VAD (energy-dip splitting, chunked, ONNX)
│   │   ├── matcher.py         # Multi-feature distance (emb+pitch+energy+spectral+MFCC)
│   │   ├── profiling.py       # Pitch/energy/MFCC profiling, relabel by pitch
│   │   ├── uncertainty.py     # Uncertain-speaker policy (dependency-free, lesson 30)
│   │   ├── attribution.py     # Post-hoc span→turn attribution (pure, lesson 30)
│   │   ├── boundary.py        # THE boundary engine — cut_between (pure, lesson 40)
│   │   └── service.py         # SpeakerService (SQLite-backed CRUD)
│   ├── voiceprint/
│   │   ├── service.py         # VoiceprintService (snippet CRUD, auto-collect, refine, merge)
│   │   ├── audit.py           # Read-only integrity audit (8 findings)
│   │   ├── rebuild.py         # Automatic from-scratch profile rebuild + its JSON queue
│   │   └── utils.py           # Audio load/convert (ffmpeg), FLAC snippets
│   ├── db/
│   │   ├── models.py          # SQLAlchemy: voiceprints, snippets, sessions, transcripts
│   │   └── manager.py         # DatabaseManager, VoiceprintDB, SnippetDB, SessionDB, TranscriptDB
│   ├── sessions/
│   │   └── manager.py         # SessionManager (SQLite-backed) — initialized, no consumer (see History)
│   ├── streaming/
│   │   ├── turn_detector.py   # Adaptive energy turn detector + turn coalescer (lesson 31)
│   │   ├── speech_gate.py    # Silero speech gate + turn-edge trim before ASR (fail-open, lesson 42)
│   │   ├── protocol.py       # Turn-frame wire format (LVT1)
│   │   ├── attribution.py    # Channel-aware live speaker attribution
│   │   └── handler.py         # WebSocket dual-channel real-time transcription
│   ├── config/
│   │   ├── settings.py        # Pydantic BaseSettings (TRANSCRIBE_ prefix)
│   │   ├── logging.py         # Structured logging (stdlib)
│   │   └── thresholds.json    # All tunable diarization/matching/VAD params
│   ├── static/
│   │   ├── viewer.js          # Speaker colors, block rendering, transcript viewer
│   │   ├── live.js            # Browser live client: LVT1 packing, JS TurnDetector/TurnCoalescer, live pane UI
│   │   └── live-worklet.js    # AudioWorkletProcessor: getUserMedia/getDisplayMedia -> 16 kHz mono int16 blocks + input auto-gain
│   └── templates/
│       ├── _nav.html          # SPA tab bar snippet (__NAV__ + __ACT_*__ markers)
│       ├── login.html         # Login + registration form + Google button
│       └── app.html           # Unified SPA: Transcribe / Live / Voiceprints / History / Settings tabs
├── tests/                    # Pure-python unit tests (pytest, no GPU needed)
│                            # test_ui_design_system.py = the CSS design system
│                            # test_live_js_protocol.py = the browser live client
│                            # test_voiceprint_consolidation.py = outlier snippets (load by path)
│                            # test_voiceprint_panes.py = the Voiceprints tab's two sub-tabs
│                            # test_user_scoping.py = per-user isolation (P1)
│                            # test_auth_credentials.py = the credential store; test_auth_routes.py = email sign-up
│                            # test_google_auth.py + test_google_routes.py = the OAuth client + routes
│                            # test_admin_routes.py = the admin gate, user table, delete + /shutdown
├── asr-client/
│   ├── transcribe_client.py    # Stdlib Windows client: SSE progress, <name>.txt output, voiceprints
│   │                           # .txt = profiles banner + [HH:MM:SS] Speaker (NN%): paragraphs —
│   │                           # format change ⇒ update mem-mcp process-transcription skill step 2
│   ├── transcribe.bat          # Drop-target wrapper: bootstraps .env + private .venv, runs client
│   ├── requirements.txt        # Empty (stdlib-only); installed into .venv when it has lines
│   ├── README.md               # Standalone-zip setup guide
│   └── .env.example            # SERVER_URL + TOKEN template
├── .github/workflows/asr-client.yml  # Builds standalone client zip on asr-client/** changes
│                                    # (stdlib-import guard + no server cross-refs; zip = artifact)
├── Dockerfile                 # pytorch/pytorch CUDA 12 runtime base (see docs/build.md)
├── docker-compose.yml         # GPU passthrough + named volumes + port 8087
├── nginx_snippet.conf         # nginx location /asr-mcp/ with proxy_pass
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── INSTALLATION.md           # install, reverse proxy, every server setting, auth setup
├── AGENTS.md
├── docs/
│   ├── api.md                  # Every route + its auth + cross-cutting conventions
│   ├── processing.md           # Diarization, turns, boundaries, ASR, live streaming
│   ├── voiceprints.md          # Profile creation, pending, integrity, consolidation
│   ├── ui.md                   # The SPA, its design system, its known traps
│   ├── uncertain-speakers.md   # User-facing policy reference (JSON shape, reasons, gates)
│   ├── boundary-measurements.md # The boundary A/B measurement + what is uncalibrated
│   ├── cohere2-whisper-evaluation.md # Cohere Transcribe 2.0 vs Whisper spike + what it did not prove
│   └── lessons/                # Per-subsystem evidence behind each numbered rule
├── README.md                   # Overview + pointers to every doc above
├── INSTALLATION.md             # Install, reverse proxy, every server setting, auth setup
```
## SQLite Schema

| Table | Primary Key | Purpose |
|-------|-------------|---------|
| `voiceprints` | `(user_id, name)` composite | Speaker embeddings, pitch, energy, MFCC stats |
| `snippets` | `id` (INTEGER) | Auto-collected audio snippets (FLAC files); `review_flag`/`review_score`/`review_reason` hold the consolidation marks |
| `sessions` | `id` (TEXT) | Session data with TTL expiration |
| `transcripts` | `id` (INTEGER) | Stored transcription results |
| `api_tokens` | `user_id` (TEXT) | One client API token per user (SHA-256 hash) |
| `credentials` | `user_id` (TEXT) | Email-registered accounts: scrypt `password_hash`, `email` (partial UNIQUE index where `email <> ''`), `email_verified_at`, `verification_token` (sha256 only), `disabled_at` |
| `google_identities` | `(provider, subject)` | One Google subject → exactly one `user_id` forever; `display_name`, `last_used_at`. NOT keyed on the email |
## API Endpoints

**The full route table — every endpoint, its auth and its conventions — is in
[docs/api.md](docs/api.md).** It is maintained there and is not duplicated here.

The rules that govern all of them:

- **Identity is a STRING resolved per request** (`get_current_user`, see Auth
  Flow above). Every DB accessor defaults to `DEFAULT_USER`, so a call site that
  forgets `user_id=` silently reads another identity's rows instead of failing.
- **Per-user scoping.** speakers, voiceprints, snippets, transcripts and the
  audio under `voices/<user_id>/` all belong to the resolved identity.
  `/api/asr/active/stream` is a 404 for another user's job; `/activity/stream`
  reports only your own; `/active/cancel` only cancels your own.
- **Admin routes** (`/api/admin/*`) and `POST /shutdown` require `require_admin`,
  which is a plain equality against `TRANSCRIBE_ADMIN_USER`. Empty means **nobody**.
- **SSE routes** yield and run heavy work off-loop (lesson 19), and `stage: "done"`
  finishes the job, so a progress event must never use it (lesson 25).
- **Long uploads return `text/event-stream`**, never JSON.

## Environment Variables

Full reference: [INSTALLATION.md#server-settings-reference](INSTALLATION.md#server-settings-reference).
Read it before adding/changing any setting.

Critical gotchas:

- **Clustering thresholds live in `asr_mcp/config/thresholds.json`, not env vars.**
  `TRANSCRIBE_DIARIZATION_THRESHOLD` exists in `config/settings.py` but is never
  read; the pipeline reads `thresholds.json -> diarization.distance_threshold`
  (or the per-request `diarization_threshold` field).
- **`docker-compose.yml` only forwards variables it lists.** Adding a value to
  `.env` is inert until compose passes it through with
  `- TRANSCRIBE_X=${TRANSCRIBE_X}`.
