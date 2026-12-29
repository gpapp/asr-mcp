# Architecture

System-shape details for operators and developers. The behavioral rules that
must survive refactors are indexed in [../AGENTS.md](../AGENTS.md) (Lessons
Learned) and the topic docs linked below. Read the linked doc when you touch the
subsystem it describes.

## Components

| Component | Port | Notes |
|-----------|------|-------|
| App | 8087 (Docker), 8080 (internal) | FastAPI + ONNX Runtime CUDA |
| Nginx | /asr-mcp/ | Proxy mount point (trailing slash!) |

## Auth flow

- Session-based auth via htpasswd file (bcrypt/apr1/sha/plain) — the legacy
  root, still the first store the login form consults.
- SessionMiddleware cookie → AuthMiddleware innermost → public paths bypass.
- Middleware order: AuthMiddleware (innermost) → SessionMiddleware → CORSMiddleware → logging.
- `TRANSCRIBE_PREFIX` sets URL prefix for redirects behind reverse proxy.
- **`get_current_user` order**: session → DB token → static key → 401. A
  **static** `TRANSCRIBE_API_KEYS` value resolves to a SYNTHETIC id
  `user_<sha256(key)[:16]>` (`api/security.py::resolve_api_key_user`), never to
  `default` — that is what keeps a static key's voiceprints out of the default
  user's library. `_websocket_user` calls the SAME resolver, so one key has one
  voiceprint scope on both transports. An unresolvable key returns `None`, so a
  caller refuses rather than falling back to a shared identity.
- **API token auth**: `X-API-Key` header with a DB token (or static `TRANSCRIBE_API_KEYS` value). `require_auth` returns 401 JSON for an invalid header (never a login redirect); valid header passes without a session. Tokens: `api_tokens` table, sha256-hashed, one per user (`TokenDB.create` replaces), plaintext returned once by `POST /api/token` (session UI card "Windows Client Token").
- **Open mode refused while registration is on**: when `TRANSCRIBE_API_KEYS` is
  empty, an unauthenticated caller would otherwise become `default` and share one
  library with every other anonymous caller. With `TRANSCRIBE_REGISTRATION_ENABLED`
  on, `get_current_user` answers 401 instead.
- **Registration** (`TRANSCRIBE_REGISTRATION_ENABLED`, off by default) lives in
  `asr_mcp/auth/` — `passwords.py` (stdlib scrypt, params travel inside the
  `scrypt$n$r$p$dklen$salt$hash` string so N can be raised), `mailer.py`, `store.py`
  (`CredentialStore` on the SQLAlchemy DB) and `api/auth_router.py`. Email sign-up
  is **throttle-then-flag** (10 attempts / 600 s per client, rightmost
  `X-Forwarded-For` hop; then the flag, 404 so a disabled route is
  indistinguishable from an unmounted one), creates an UNVERIFIED row, mails a
  single-use link (token stored as sha256 only), and **never signs anybody in**.
  A mail failure DELETES the row (503) — no half-made accounts.
- **Google sign-in** (`asr_mcp/auth/google_auth.py`, stdlib urllib, no JWT lib):
  `/api/auth/google/start` mints `secrets.token_urlsafe(24)` into
  `session["oauth_state"]` and is gated on **configuration, not the registration
  flag** (turning registration off must not sign out existing users). The callback
  blanks the state first (consumed either way), compares with `hmac.compare_digest`,
  exchanges the code and fetches userinfo. A Google sign-up's `user_id` **is the
  normalised email address** — Google already verified it, so no confirmation mail
  — and it is refused when `email_verified is not True`, when registration is off,
  or when the address is already a vault key. Identity is resolved by **subject,
  never by address**: `email_taken` deliberately does NOT consult
  `google_identities`, so a username signup for an address a Google vault uses is
  allowed and safe (the two accounts stay separate).
- **Admin** (`TRANSCRIBE_ADMIN_USER`, default empty ⇒ **nobody**): `is_admin_user`
  is a plain equality against the deployment constant; `require_admin` guards
  `GET /api/admin/users`, the disable/enable routes, `DELETE /api/admin/users/{id}`
  and `POST /shutdown`. An admin delete **keeps** the user's
  voiceprints/snippets/transcripts/audio and reports the counts, unless the
  opt-in `?purge=true` also drops the rows and `rmtree`s `voices/<user_id>/`.
- **Client no-save**: Windows client calls `/api/asr/transcribe/upload?save=false` → TranscriptDB.save skipped; voiceprint snippet uploads are still persisted. Exception: if the SSE consumer disconnects before `done` (`event_stream` sets `client_disconnected` on GeneratorExit/CancelledError), the transcript IS saved so it appears in the web UI history. Save logic lives in `run_transcribe`'s `_persist_transcript(reason)` (both the main path and the no-segments path call it on disconnect).

## GPU backend

- **CUDA library preload**: `model_loader.py` runs `_preload_cuda_libs()` at module import — `import torch` then `ctypes.CDLL(libcudnn.so.9/libcublas.so.12/libcublasLt.so.12, RTLD_GLOBAL)`. The base image has no cuDNN in system paths (only the pip `nvidia-cudnn-cu12` wheel); ORT cannot find it alone and would silently fall back to CPU, then crash on `GPU_SHRINK_RUN_OPTIONS` (`Did not find an arena based allocator ... gpu:0`). Any refactor that removes a module-level `import torch` (e.g. from `streaming/handler.py`) can regress this — keep the preload or re-add torch import.
- **ASR Encoder** (CohereBackend): ONNX Runtime CUDA EP — chunked input for long audio (>30s). Arena cap `gpu_memory_limit_gb×0.625` (2560 MiB @ 4GB) + `cudnn_conv_algo_search: HEURISTIC`. OOM escalation (`_run_encoder`): reload fresh arena → retry GPU → cached CPU session (success = no error field).
- **ASR Decoder**: ONNX Runtime CPU — receives `encoder_hidden_states` + KV caches (8 layers).
- **ECAPA-TDNN512 Embedding**: ONNX Runtime CUDA EP (192-dim) — fbank chunking (60s max); arena cap `min(gpu_memory_limit_gb/4, 768 MiB)`; OOM → cached CPU session (`_run_with_cpu_fallback`).
- **Silero VAD**: ONNX Runtime CPU — inputs `input`/`state`/`sr`, **two** outputs `output` + `stateN`; feed `stateN` back as the next frame's `state` (both `speech_gate.frame_speech_probs` and `speaker/vad.run_vad_onnx`) — scoring statelessly halves the speech probability and makes the live gate false-reject real speech.
- **Arena shrinkage**: every GPU run passes `GPU_SHRINK_RUN_OPTIONS` (`memory.enable_memory_arena_shrinkage=gpu:0`, defined in `model_state.py`) so arenas release after each run instead of holding peak until session reload. Reload helpers clear the old session + `gc.collect()` BEFORE constructing the new one (no double-arena peak).
- Peak VRAM: ~2.6GB with caps (target card: GTX 1650, 4096 MiB).

## Model lifecycle

- **No auto-load at server start** — `server.py` lifespan does NOT load models; first GPU request calls `state.ensure_ready()`. Endpoint rule: any endpoint that embeds/transcribes/diarizes must call `ensure_ready()` (or be behind a handler that does).
- **Backend-driven state** — `ModelState.backend` holds the active ASR backend instance (`cohere` | `qwen3-asr` | `whisper`, chosen by `TRANSCRIBE_ASR_MODEL`; compare via `transcribers.resolve_backend_name()` so case/whitespace can't cause a reload loop). `state.is_ready` = backend loaded **and** `embedding_session` **and** `vad_session`; `reload_models()` picks/loads the backend via `transcribers.get_backend()`, then fills vad+embedding. `unload_models()` delegates to `backend.unload()` + drops embedding/vad. Transcriber is a thin facade: `core/transcriber.py` forwards `transcribe_audio_sync(audio=...)` to `state.backend`.
- **TTL**: `model_ttl_minutes` (default **5**) — monitor in `server.py` unloads idle models only when `state.any_loaded and idle > ttl` AND `job_state.get_running() is None`. Never unload mid-job.
- **Phase unloads** (models not needed in a phase get freed for the next):
  - `/diarize` + `/diarize/upload`: `unload_encoder()` at job start (diarize never uses the encoder; `Diarizer.run()` gates on `vad_session`+`embedding_session` only, NOT `is_ready` — the encoder is intentionally unloaded)
  - `/transcribe/upload`: `unload_embedding()` right after the `diarization_complete` SSE emit (auto-collect + boundary refinement already done; embedding never used again)
- **Live session resolution**: NEVER pin a copy of `state.*_session` into other objects. `VoiceprintService._emb_session()` resolves `state.embedding_session` at call time (`set_embedding_session` has zero callers — pins caused `'NoneType' has no attribute get_inputs'` after lazy unload).

## Whisper backend (`TRANSCRIBE_ASR_MODEL=whisper`)

- **faster-whisper / CTranslate2**, default model `large-v3-turbo`, always **quantized**: `TRANSCRIBE_WHISPER_COMPUTE_TYPE=auto` → `int8_float16` on CUDA / `int8` on CPU (~1.0GB VRAM measured on the GTX 1650; fp16 would be ~1.6GB + spikes).
- **Load escalation**: requested compute type → `int8` on CUDA → `int8` on CPU; each failed attempt is logged and the model freed first. Runtime CUDA OOM rebuilds the model on CPU (`_fallback_to_cpu`) and retries the whole transcription once.
- **Timestamps**: passes `without_timestamps=False` — segment-level start/end feed `_transcribe_file`'s speaker attribution (the faster-whisper default `True` yields one coarse segment per file). Progress events map segment end times onto 30s windows (`progress_cb(win, est_windows, partial_text, new_segments)`).
- **Confidence**: each whisper segment carries `confidence = exp(avg_logprob)` clamped to 0..1 (`TimedSegment.confidence` is optional; cohere/qwen3 leave it `None` → client omits the `(NN%)` suffix). Note faster-whisper hard-sets `language_probability=1.0` when language is forced — the log line prints `requested=<x> lang=<detected>` to distinguish forced from detected.
- **Style anchor (`STYLE_ANCHOR` initial_prompt)**: applied **only when the explicit language is `en`** (or caller `context` is non-empty, which always wins); `auto` and non-English forced decodes get no default prompt. Without an anchor, long-form/room-audio English decodes can lock into a lowercase, unpunctuated style from the FIRST segment (0/251 segments punctuated on a 34-min recording) and `condition_on_previous_text=True` propagates it for the whole file; degraded-audio sentence density 4.6 → 17.6 per 1000 letters, clean English unchanged. The anchor is English text: applying it to a forced `hu` live decode made Whisper echo/translate English fragments, and `auto` applies the prompt before detection so it biases detection. Do NOT "fix" this by flipping `condition_on_previous_text=False` — it *reduces* punctuation density on clean English (15.6 → 8.2 per 1000 letters, measured), and do not re-enable the anchor for non-English languages without an in-container translation check (`tests/test_whisper_prompt.py` pins the call site).
- **Dependency hazard**: `faster-whisper` depends on the CPU `onnxruntime` wheel; both wheels write the same `site-packages/onnxruntime/` files, so installing the CPU wheel last silently kills the CUDA EP (then `GPU_SHRINK_RUN_OPTIONS` crashes — lesson 5). The Dockerfile removes CPU `onnxruntime` and installs `onnxruntime-gpu --no-deps` last. Keep that guarantee.
- Model download lands in `models/faster-whisper/<spec>/` (mounted volume); `_ensure_local_model` skips the download once `config.json` + `model.bin` exist.

## Audio format

Input: mp3, mp4, mkv, flac, ogg, m4a, wav, webm, opus — auto-converted to WAV PCM
16 kHz mono via ffmpeg. **Snippets are stored as FLAC** (lossless, compressed).

## See also

- [processing.md](processing.md) — diarization pipeline, turn preparation, boundary engine, ASR backends, live streaming.
- [voiceprints.md](voiceprints.md) — profile creation, pending profiles, integrity/rebuild, consolidation.
- [ui.md](ui.md) — SPA structure, design system, live tab.
- [api.md](api.md) — routes and auth.
- [build.md](build.md) — Docker image/build notes.
- [lessons/](lessons/) — evidence behind the rules in AGENTS.md.
