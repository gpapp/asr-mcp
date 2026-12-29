# Executor + Voiceprint Parallelism Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Keep the FastAPI event loop responsive during transcription/diarization and allow voiceprint DB/file operations in parallel with transcription, while serializing GPU/model-state work safely.

**Architecture:** Add a single model/GPU lane (async lock + executor offload) around `ModelState` phase transitions and embedding/VAD/backend use. Offload diarization and voiceprint heavy sync service methods to the executor; keep SSE progress thread-safe. Leave DB/file-only voiceprint endpoints running in executor without the model lock.

**Tech Stack:** Python 3, FastAPI/Starlette, asyncio, concurrent.futures ThreadPoolExecutor, pytest.

**Spec:** `docs/superpowers/specs/2026-12-29-executor-voiceprint-parallelism-design.md`

## Global Constraints

- No simultaneous GPU/model inference or model load/unload across transcription and voiceprint work; one model lane owner at a time.
- No heavy sync work on the asyncio event loop (diarization, model load/unload, embedding-based voiceprint service methods).
- Preserve existing endpoint/SSE contracts and `stage`/`phase` semantics; additive status fields only.
- Keep `job_state` single active transcribe/diarize job behavior.
- Auth/scoping rules unchanged; never broaden access.

## Review Focus

- Worker-thread progress callbacks touching asyncio queues directly (must use `loop.call_soon_threadsafe`, not `put_nowait` from thread except through loop).
- Nested/reentrant model-lane lock acquisition causing deadlock (e.g. lane wrapper calling code that reacquires lane).
- Voiceprint endpoint classified as DB-only but actually calling `ensure_diarize_ready()` / embedding code (causes model contention).
- Diarizer async/sync wrapper mismatch leaving event loop blocked or dropping progress events.
- GPU-needing voiceprint op during active transcription mutating/unloading shared model state.

---

### Task 1: Model lane primitives

**Files:**
- Modify: `asr_mcp/core/model_state.py`
- Test: `tests/test_model_lane.py`

**Interfaces:**
- Consumes: existing `state`, `executor` global, `ModelState` methods.
- Produces: `state.model_lock` (asyncio.Lock, lazily created), `state.model_lane_owner: str | None`, `get_executor() -> ThreadPoolExecutor`, `async run_in_executor(fn, *args)` helper, `async run_model_lane(owner: str, fn, *args)` that acquires `model_lock`, sets/clears owner, runs `fn` in executor.

- [ ] **Step 1: Write the failing test**

```python
import asyncio
import asr_mcp.core.model_state as ms


def test_run_model_lane_serializes_and_sets_owner():
    ms.executor = __import__("concurrent.futures").futures.ThreadPoolExecutor(max_workers=2)
    ms.state.model_lock = asyncio.Lock()
    ms.state.model_lane_owner = None
    events = []

    def work(name):
        events.append(("start", name, ms.state.model_lane_owner))
        import time; time.sleep(0.05)
        events.append(("end", name, ms.state.model_lane_owner))

    async def main():
        await asyncio.gather(
            ms.run_model_lane("a", work, "a"),
            ms.run_model_lane("b", work, "b"),
        )

    asyncio.run(main())
    assert events[0][2] in ("a", "b")
    assert not (events[0][0] == "start" and events[1][0] == "start" and events[0][1] != events[1][1])
    assert ms.state.model_lane_owner is None
    ms.executor.shutdown(wait=False)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /data/opt/asr-mcp && pytest tests/test_model_lane.py -v`
Expected: FAIL because `run_model_lane`/`get_executor`/`model_lane_owner` do not exist.

- [ ] **Step 3: Implement minimal lane API in `asr_mcp/core/model_state.py`**

Add `import asyncio` (type-safe lazy lock creation), `model_lock` and `model_lane_owner` on `ModelState`, `get_executor()` returning existing global executor, `async run_in_executor(fn, *args)` using `loop.run_in_executor(get_executor(), ...)`, and `async run_model_lane(owner, fn, *args)` that `async with state.model_lock:` sets owner, awaits run_in_executor, clears owner in `finally`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /data/opt/asr-mcp && pytest tests/test_model_lane.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add asr_mcp/core/model_state.py tests/test_model_lane.py
git commit -m "feat: add serialized model lane executor helpers"
```

### Task 2: Offload diarization/model transitions in ASR router

**Files:**
- Modify: `asr_mcp/diarization/pipeline.py`
- Modify: `asr_mcp/api/asr_router.py`
- Test: `tests/test_diarize_refinement.py` (existing) and `tests/test_model_lane.py` (extend)

**Interfaces:**
- Consumes: `Diarizer.run(...)` async API, `state.ensure_diarize_ready/ensure_backend_ready/unload_embedding`, `run_model_lane`.
- Produces: `Diarizer.run_sync(self, ..., progress_callback=None)` sync method (same work as `run` but no `await`; callback is sync), `Diarizer.run` delegates to sync logic via thin wrapper or remains compatible; ASR router uses `run_model_lane`/executor for diarization and model transitions with thread-safe progress.

- [ ] **Step 1: Write the failing test**

```python
def test_diarizer_has_run_sync():
    from asr_mcp.diarization.pipeline import Diarizer
    assert callable(getattr(Diarizer, "run_sync", None))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /data/opt/asr-mcp && pytest tests/test_model_lane.py -v`
Expected: FAIL (`run_sync` missing).

- [ ] **Step 3: Implement sync diarization path**

Extract the body of `Diarizer.run` into `run_sync(...)` with sync `progress_callback` (call directly, no await). Make `run(...)` call `run_sync` through a small async adapter when callback is async (or keep `run` as `async` wrapper that calls `run_sync` and supports async callback by using `asyncio.get_running_loop()` only when needed). Keep behavior identical.

In `asr_router.run_transcribe`/`run_diarize`, replace direct `await diarizer.run(...)` with executor call under model lane; pass a sync callback that uses `loop.call_soon_threadsafe(queue.put_nowait, evt)` and `job_state.publish(evt)`. Move `state.unload_embedding()` / `state.ensure_backend_ready()` into executor/model lane calls.

- [ ] **Step 4: Run tests**

Run: `cd /data/opt/asr-mcp && pytest tests/test_diarize_refinement.py tests/test_model_lane.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add asr_mcp/diarization/pipeline.py asr_mcp/api/asr_router.py tests/test_model_lane.py
git commit -m "fix: offload diarization and model transitions from event loop"
```

### Task 3: Offload voiceprint router endpoints by lane

**Files:**
- Modify: `asr_mcp/api/voiceprint_router.py`
- Modify: `asr_mcp/voiceprint/service.py` (only if small wrapper needed)
- Test: `tests/test_voiceprint_panes.py` (existing) and `tests/test_model_lane.py` (extend)

**Interfaces:**
- Consumes: `_get_service`, service methods, `run_model_lane`, `run_in_executor`.
- Produces: DB/file-only handlers offloaded via executor; GPU-needing handlers offloaded via model lane. No endpoint performs heavy sync service work on event loop.

- [ ] **Step 1: Write the failing test**

```python
def test_voiceprint_router_imports_lane_helpers():
    src = open("asr_mcp/api/voiceprint_router.py").read()
    assert "run_model_lane" in src or "model_lane" in src
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /data/opt/asr-mcp && pytest tests/test_model_lane.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement lane-aware handlers**

Classify endpoints:
- DB/file lane (no embedding/model): `list_speakers`, `list_pending_profiles`, `list_snippets`, `pending_profile_candidates`, `voiceprint_integrity`, delete/read endpoints that do not embed, `rename_speaker` (DB/files/transcript text only; remove `ensure_gpu` from this path).
- GPU/model lane: `confirm_pending_profile`, `merge_pending_profile`, `merge_speakers`, `upload_snippet`, `refine_speaker`, consolidate/rebuild/rescan operations that embed/refine.
Do not call `_get_service(..., ensure_gpu=True)` on the event loop; for GPU-lane handlers acquire model lane then call service inside executor (ensure diarize readiness inside lane). Keep response shapes unchanged.

- [ ] **Step 4: Run tests**

Run: `cd /data/opt/asr-mcp && pytest tests/test_voiceprint_panes.py tests/test_model_lane.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add asr_mcp/api/voiceprint_router.py asr_mcp/voiceprint/service.py tests/test_model_lane.py
git commit -m "fix: run voiceprint management off event loop with model lane"
```

### Task 4: Rebuild drain and status metadata

**Files:**
- Modify: `asr_mcp/server.py`
- Modify: `asr_mcp/core/job_state.py` (additive only if needed)
- Modify: `asr_mcp/core/model_state.py` (owner/status helper)
- Test: `tests/test_model_lane.py`

**Interfaces:**
- Consumes: `run_model_lane`, `state.model_lane_owner`.
- Produces: startup rebuild drain uses model lane; `/health` includes additive `model_lane` object (`busy`, `owner`) without breaking existing fields.

- [ ] **Step 1: Write failing test**

```python
def test_model_lane_status_shape():
    from asr_mcp.core.model_state import state
    assert hasattr(state, "model_lane_owner")
```

- [ ] **Step 2: Run test to verify it fails/passes as appropriate**

Run: `cd /data/opt/asr-mcp && pytest tests/test_model_lane.py -v`
Expected: PASS after Task 1; extend with status helper assertion if added.

- [ ] **Step 3: Implement additive status**

In `server.py` rebuild drain, wrap ensure+rebuild in `run_model_lane("rebuild", ...)` or equivalent. In health endpoint add `"model_lane": {"busy": bool(state.model_lane_owner), "owner": state.model_lane_owner}`.

- [ ] **Step 4: Run tests**

Run: `cd /data/opt/asr-mcp && pytest tests/test_model_lane.py tests/test_user_scoping.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add asr_mcp/server.py asr_mcp/core/model_state.py asr_mcp/core/job_state.py tests/test_model_lane.py
git commit -m "feat: report model lane status and serialize rebuild drain"
```

### Task 5: Verification

**Files:**
- No code changes expected.

- [ ] **Step 1: Run targeted tests**

Run: `cd /data/opt/asr-mcp && pytest tests/test_model_lane.py tests/test_diarize_refinement.py tests/test_voiceprint_panes.py tests/test_user_scoping.py -v`
Expected: PASS.

- [ ] **Step 2: Run broader safe tests (non-GPU, touched areas)**

Run: `cd /data/opt/asr-mcp && pytest tests/test_job_state_conflicts.py tests/test_transcript_state.py tests/test_learning_boundaries.py -v` (only if present/relevant)
Expected: PASS or explain pre-existing/environment failures.

- [ ] **Step 3: Manual smoke note**

Verify in runtime: start transcription upload, concurrently call `GET /api/voiceprint/speakers` and a GPU-needing voiceprint action; server responds (second waits for lane, does not freeze).

- [ ] **Step 4: Commit any test fixups**

```bash
git add -p
git commit -m "test: cover executor/model lane responsiveness"
```
