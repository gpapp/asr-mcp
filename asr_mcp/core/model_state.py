import asyncio
import hashlib
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Optional

import numpy as np
import onnxruntime as ort

logger = logging.getLogger("asr_mcp.core.model_state")

EMBEDDING_CACHE_MAX_SIZE = 5000

# Shrink the GPU arena after every run — without this the arena only
# releases on full session reload (reload_encoder_session / reload_embedding_session).
GPU_SHRINK_RUN_OPTIONS = ort.RunOptions()
GPU_SHRINK_RUN_OPTIONS.add_run_config_entry(
    "memory.enable_memory_arena_shrinkage", "gpu:0"
)


class KVCachePool:
    def __init__(self, num_layers: int, num_heads: int, head_dim: int,
                 max_ctx: int, pool_size: int = 4, device: str = "cpu"):
        self._num_layers = num_layers
        self._num_heads = num_heads
        self._head_dim = head_dim
        self._max_ctx = max_ctx
        self._device = device
        self._pool: list[dict] = []
        self._lock = threading.Lock()
        self._pool_size = pool_size

    def _create_cache(self) -> dict:
        cache = {}
        for i in range(self._num_layers):
            k = np.zeros((1, self._num_heads, 0, self._head_dim), dtype=np.float32)
            v = np.zeros((1, self._num_heads, 0, self._head_dim), dtype=np.float32)
            cache[f"past_key_values.{i}.key"] = k
            cache[f"past_key_values.{i}.value"] = v
        return cache

    @contextmanager
    def acquire(self):
        cache = None
        with self._lock:
            if self._pool:
                cache = self._pool.pop()
        if cache is None:
            cache = self._create_cache()
        try:
            yield cache
        finally:
            with self._lock:
                if len(self._pool) < self._pool_size:
                    self._pool.append(cache)


class LRUCache:
    def __init__(self, max_size: int = EMBEDDING_CACHE_MAX_SIZE):
        self._max_size = max_size
        self._cache: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self._order: list[str] = []

    @staticmethod
    def _make_key(data: np.ndarray) -> str:
        return hashlib.md5(data.tobytes()).hexdigest()

    def get(self, key: str) -> Optional[np.ndarray]:
        with self._lock:
            if key in self._cache:
                self._order.remove(key)
                self._order.append(key)
                return self._cache[key].copy()
            return None

    def get_by_data(self, data: np.ndarray) -> Optional[np.ndarray]:
        key = self._make_key(data)
        return self.get(key)

    def put(self, key: str, value: np.ndarray):
        with self._lock:
            if key in self._cache:
                self._order.remove(key)
            elif len(self._cache) >= self._max_size:
                oldest = self._order.pop(0)
                del self._cache[oldest]
            self._cache[key] = value.copy()
            self._order.append(key)

    def put_data(self, data: np.ndarray, value: np.ndarray):
        key = self._make_key(data)
        self.put(key, value)

    def __len__(self):
        with self._lock:
            return len(self._cache)

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._order.clear()


class ModelState:
    def __init__(self):
        self.backend = None  # ASRBackend instance (encoder/decoder/model owned by it)
        self.embedding_session = None
        self.vad_session = None
        self.device = "cpu"
        self.settings = None
        self.embedding_cache = LRUCache()
        self._last_used: float = 0.0
        self._lock = threading.Lock()
        self.model_lock: asyncio.Lock | None = None
        self.model_lane_owner: str | None = None

    @property
    def is_ready(self) -> bool:
        return bool(
            self.backend is not None
            and self.backend.is_loaded
            and self.embedding_session is not None
            and self.vad_session is not None
        )

    @property
    def ready_for_diarize(self) -> bool:
        """Diarization only needs VAD + embedding (never the ASR backend)."""
        return bool(self.vad_session is not None and self.embedding_session is not None)

    @property
    def ready_for_transcribe(self) -> bool:
        """Transcription turns only need the ASR backend (diarization is done)."""
        return bool(self.backend is not None and self.backend.is_loaded)

    @property
    def any_loaded(self) -> bool:
        return bool(
            (self.backend is not None and self.backend.is_loaded)
            or self.embedding_session is not None
            or self.vad_session is not None
        )

    def touch(self):
        """Record last usage time."""
        self._last_used = time.monotonic()

    def idle_seconds(self) -> float:
        """Seconds since last usage. Returns 0 if never used."""
        if self._last_used == 0:
            return 0
        return time.monotonic() - self._last_used

    def unload_models(self):
        """Unload all loaded models to free VRAM."""
        import gc
        with self._lock:
            loaded = []
            if self.backend is not None:
                if self.backend.is_loaded:
                    loaded.append("asr_backend")
                self.backend.unload()
            if self.embedding_session is not None:
                self.embedding_session = None
                loaded.append("embedding_session")
            if self.vad_session is not None:
                self.vad_session = None
                loaded.append("vad_session")
            if not loaded:
                return
            logger.info("Unloading models (idle %.0fs): %s", self.idle_seconds(), ", ".join(loaded))
            self._last_used = 0.0
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        log_gpu_memory("models unloaded")
        logger.info("Models unloaded")

    def unload_encoder(self):
        if self.backend is not None:
            self.backend.unload_encoder()

    def unload_embedding(self):
        import gc
        with self._lock:
            if self.embedding_session is None:
                return
            logger.info("Unloading embedding session (VRAM)")
            self.embedding_session = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        log_gpu_memory("embedding unloaded")


    def _ensure_settings(self):
        if not self.settings:
            from asr_mcp.config.settings import get_settings
            self.settings = get_settings()
        return self.settings

    def _ensure_backend(self, gc) -> None:
        """Load/pick the ASR backend per TRANSCRIBE_ASR_MODEL (no-op if loaded)."""
        from asr_mcp.transcribers import get_backend, resolve_backend_name
        settings = self._ensure_settings()
        if self.backend is None or self.backend.name != resolve_backend_name(settings):
            if self.backend is not None:
                self.backend.unload()
                gc.collect()
            self.backend = get_backend(settings)
        if not self.backend.is_loaded:
            logger.info("Loading ASR backend '%s'...", self.backend.name)
            self.backend.load(settings)

    def _ensure_vad_embedding(self) -> None:
        """Load VAD + embedding sessions (no-op if present)."""
        from asr_mcp.core.model_loader import (
            load_vad_session,
            load_embedding_session,
        )
        settings = self._ensure_settings()
        if self.vad_session is None:
            logger.info("Loading VAD session (CPU)...")
            self.vad_session = load_vad_session(settings)
        if self.embedding_session is None:
            logger.info("Loading embedding session...")
            self.embedding_session = load_embedding_session(settings)

    def reload_models(self):
        """Load any missing models (full cold start or granular fill)."""
        if self.is_ready:
            self.touch()
            return
        import gc
        try:
            self._ensure_backend(gc)
            self._ensure_vad_embedding()
            self.touch()
            if self.is_ready:
                logger.info("Models ready")
            else:
                logger.warning("Model load incomplete")
        except Exception as e:
            logger.error("Failed to reload models: %s", e)

    def ensure_diarize_ready(self):
        """Load only what diarization needs (VAD + embedding, no ASR backend).

        If a backend is already resident (e.g. from a prior transcription), unload
        it first so diarization never competes with it for VRAM.
        """
        if self.ready_for_diarize and not self.ready_for_transcribe:
            self.touch()
            return
        import gc
        try:
            if self.backend is not None and self.backend.is_loaded:
                logger.info("Unloading ASR backend before diarization (VRAM)")
                self.backend.unload()
                gc.collect()
            self._ensure_vad_embedding()
            self.touch()
        except Exception as e:
            logger.error("Failed to load diarize models: %s", e)

    def ensure_backend_ready(self):
        """Load only the ASR backend (transcription turns, post-diarization)."""
        if self.ready_for_transcribe:
            self.touch()
            return
        import gc
        try:
            self._ensure_backend(gc)
            self.touch()
        except Exception as e:
            logger.error("Failed to load ASR backend: %s", e)

    def ensure_ready(self):
        """Ensure models are loaded, reload if needed, and record usage."""
        if not self.is_ready:
            self.reload_models()
        if self.is_ready:
            self.touch()

    def clear_gpu_memory(self):
        import gc
        if self.backend is not None:
            self.backend.unload()
        self.embedding_session = None
        self.vad_session = None
        gc.collect()


state = ModelState()
executor: Optional[ThreadPoolExecutor] = None
model_executor: Optional[ThreadPoolExecutor] = None


def get_executor() -> ThreadPoolExecutor | None:
    return executor


def get_model_executor() -> ThreadPoolExecutor | None:
    return model_executor or executor


async def run_in_executor(fn, *args):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(get_executor(), lambda: fn(*args))


async def run_model_lane(owner: str, fn, *args):
    if state.model_lock is None:
        state.model_lock = asyncio.Lock()
    async with state.model_lock:
        state.model_lane_owner = owner
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(get_model_executor(), lambda: fn(*args))
        finally:
            state.model_lane_owner = None


def run_embedding(input_feed: dict) -> list[np.ndarray]:
    import onnxruntime as ort
    output_names = [o.name for o in state.embedding_session.get_outputs()]
    return state.embedding_session.run(output_names, input_feed,
                                       run_options=GPU_SHRINK_RUN_OPTIONS)


#: Substrings that mean "the GPU could not give this run the memory it asked
#: for". Every backend is gated on this one predicate (lesson 5), so a new
#: runtime has to be added HERE rather than at each call site.
_GPU_OOM_MARKERS = (
    # ONNX Runtime / CUDA allocator
    "failed to allocate memory",
    "out of memory",
    "out_of_memory",
    "available memory of",
    "smaller than requested bytes",
    "cuda_error_out_of_memory",
    "cudaerr_oom",
    # The driver's own spelling of the same thing, which CTranslate2 surfaces.
    "cudaerrormemoryallocation",
    # cuBLAS, which fails at cublasCreate() -- i.e. before a single weight of
    # ours is placed -- when the card is too full to hold its own workspace.
    # Reported as CUBLAS_STATUS_ALLOC_FAILED, which contains none of the
    # allocator wording above. Matched loosely on purpose: ANY cuBLAS failure
    # means the GPU path is unusable for this run, and the recovery is the same
    # (rebuild on CPU), so a broad match costs a slower turn and never a wrong
    # answer. Being unrecognised here is what turned a recoverable condition
    # into a dead transcription.
    "cublas",
)


def is_gpu_oom(err: BaseException) -> bool:
    s = str(err).lower()
    return any(marker in s for marker in _GPU_OOM_MARKERS)


def log_gpu_memory(tag: str) -> None:
    """Best-effort GPU memory usage log (for OOM diagnosis)."""
    try:
        import subprocess
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            lines = [ln.strip() for ln in r.stdout.strip().splitlines() if ln.strip()]
            logger.info("GPU memory [%s]: %s MiB used / %s MiB total",
                        tag, " | ".join(l.split(",")[0] for l in lines),
                        " | ".join(l.split(",")[1] for l in lines))
    except Exception:
        logger.debug("GPU memory query unavailable [%s]", tag, exc_info=True)
