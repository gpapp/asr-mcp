# Executor + Voiceprint Parallelism Design

## Intent

Stop transcription/diarization work from freezing the FastAPI event loop, and make voiceprint management responsive while a transcription job is running. GPU-needing voiceprint operations may be queued behind the active model job; DB/file-only operations may run in parallel.

Chosen approach: **option 1 (responsive + serialized GPU/model state)**.

## Goals

- No heavy diarization/model-load/model-unload/embedding work on the asyncio event loop.
- Voiceprint API stays responsive during transcription/diarization.
- DB/file-only voiceprint operations can run in parallel with transcription.
- GPU/embedding-needing voiceprint operations are accepted safely and executed when the model lane is free (not dropped, not run concurrently with conflicting model use).
- Preserve existing endpoint contracts/SSE fields; add only status metadata where needed.

## Non-goals / Anti-goals

- No simultaneous GPU inference between transcription and voiceprint embedding work.
- No multi-worker uvicorn model sharing.
- No change to diarization/transcription/voiceprint math or thresholds.
- No silent fallback that risks wrong speaker attribution or GPU OOM.

## Constraints (load-bearing)

- `ModelState` is global and mutable (`backend`, `embedding_session`, `vad_session`); transcription switches phases (diarize uses VAD+embedding, then unload embedding, then load ASR backend).
- GPU budget is limited (project targets small GPUs, 4GB context in docs/lessons); embedding and ASR backends must not contend.
- `job_state` currently enforces one active transcribe/diarize job.
- Voiceprint endpoints currently call sync service methods directly; some need embeddings (`ensure_gpu=True`).

## Approaches considered

1. **Responsive + serialized GPU (chosen).** Offload heavy work to executor; serialize model/GPU lane with an async lock. DB/file lane runs concurrently. Safe, minimal.
2. **Two-lane scheduling with explicit voiceprint job records.** Same safety model plus visible queued/running voiceprint job state. Slightly more code; useful for UI status.
3. **True simultaneous inference.** Keep models resident together and run concurrently. Rejected for VRAM/safety/complexity.

## Design

### Lanes

- **Model/GPU lane (serialized)**
  - Owns `ModelState` phase transitions and any embedding/VAD/backend inference.
  - Guarded by `state.model_lock` (asyncio lock). Only lock holder may load/unload/switch/use model sessions.
  - Heavy sync work runs via `loop.run_in_executor(...)` while holding/representing lane ownership.

- **DB/file lane (concurrent, bounded)**
  - DB and filesystem-only voiceprint operations.
  - Runs in executor (bounded). No model lock.
  - Can run while transcription is active.

### Operation classification

- **GPU/model lane:** diarization run, `ensure_diarize_ready`, `ensure_backend_ready`, `unload_embedding`, `unload_models`/TTL unload decision path, voiceprint `confirm_pending`, `merge_pending_into`, `merge_speakers` (because of refine), `upload_snippet` (embedding), `refine_speaker`, `consolidate_speaker`, rescan rebuild/refine passes, voiceprint rebuild queue drain, auto-collect embedding work.
- **DB/file lane (parallel-safe):** list speakers/snippets/pending/candidates, integrity report/read, rename speaker (DB/files/transcript text; no embedding), delete snippet/profile DB/file ops that do not recompute embeddings, transcript/history reads.
- **Rule:** if an endpoint may compute embeddings or call `ensure_diarize_ready()`, it uses GPU/model lane.

### ASR/diarization path

- In `asr_router.run_transcribe` / `run_diarize`:
  - run audio load/convert prep as needed off-loop where blocking;
  - run `diarizer.run(...)` via executor-safe wrapper (progress callbacks emitted with `loop.call_soon_threadsafe` to queue put);
  - run `state.unload_embedding()` / `state.ensure_backend_ready()` in executor under model lane;
  - keep decode offloaded (already is).
- SSE behavior unchanged (`stage`, `progress`, `phase`, `done` semantics preserved).

### Voiceprint path

- Voiceprint router handlers become thin async wrappers:
  - DB/file-only handlers: `await run_in_executor(...)` calling service sync method.
  - GPU/model handlers: `await model_lane_run(...)` which acquires model lock and runs service sync method in executor.
- `VoiceprintService.auto_collect_from_diarization_async` remains executor offloaded and must respect model lane when embedding is used.
- Consolidation/merge/refine return normal responses after completion; server remains responsive while they wait.

### Status/observability

- Extend health/job metadata with model lane state: idle/busy, owner (`transcription`/`voiceprint`/`rebuild`), operation name.
- Do not break existing `active_job` schema; add additive fields.

### Concurrency safety

- `ModelState.model_lock` is the single serialization point for model mutations/use.
- Keep `job_state` single active transcription/diarize job.
- DB managers remain per-request/per-task; SQLite writes remain short-lived.
- No endpoint may hold event loop during heavy work.

## Files expected to change

- `asr_mcp/core/model_state.py` (lane lock/helpers, executor helpers)
- `asr_mcp/api/asr_router.py` (offload diarization/model transitions)
- `asr_mcp/api/voiceprint_router.py` (lane-aware handler offload)
- `asr_mcp/voiceprint/service.py` (async/executor-safe heavy method wrappers where needed)
- `asr_mcp/server.py` (executor sizing/lifecycle, rebuild drain uses lane)
- `asr_mcp/core/job_state.py` and/or health payload (additive status)
- tests for non-blocking/lane behavior (targeted)

## Risks

- Deadlock if model lock is acquired reentrantly/nested inconsistently. Mitigation: one helper API, no nested lane acquisition.
- Progress callbacks from worker threads must not touch event-loop objects directly. Mitigation: `call_soon_threadsafe`.
- DB/file parallel voiceprint ops can conflict on same speaker. Mitigation: keep operations idempotent where possible; consider per-speaker lock only if needed (defer unless proven).

## Verification

- Targeted unit tests for lane locking/helpers and router offload behavior.
- Existing tests related to touched modules.
- Manual/automated smoke: start transcription, call voiceprint list/rename during run (responsive), call consolidate/merge during run (completes after lane available, server responsive).
- Run tests through subagent per project AGENTS. 

## Open call (approved by user)

User selected option 1 and said "go on" — interpreted as approval to proceed to implementation planning on this design.
