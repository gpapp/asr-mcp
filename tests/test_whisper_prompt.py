"""The Whisper style anchor is English-only.

``STYLE_ANCHOR`` is a punctuated English meeting prompt.  Applying it
unconditionally as ``initial_prompt`` made Whisper translate/echo English on
non-English forced-language live turns (the Hungarian podcast emitted "It was a
long time ago" and literal echoes of the anchor's wording) and bias language
detection for ``auto``.  These tests drive ``WhisperBackend._run`` with a fake
model that records the real ``model.transcribe(...)`` kwargs, so they pin the
call site and not just a helper.
"""

import sys
import types

import numpy as np
import pytest

# whisper.py imports pydantic Settings at module import; the host test env does
# not have pydantic (the container does).  The remaining modules are pure numpy.
pytest.importorskip("pydantic", reason="whisper backend imports Settings")
pytest.importorskip("numpy")

from asr_mcp.transcribers.whisper import (  # noqa: E402
    STYLE_ANCHOR,
    WhisperBackend,
)


class _FakeModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, arr, **kwargs):
        self.calls.append(kwargs)
        info = types.SimpleNamespace(
            language=kwargs.get("language") or "hu",
            language_probability=1.0,
            duration_after_vad=len(arr) / 16000.0,
        )
        return iter(()), info


def _backend(monkeypatch):
    # ``_run`` imports is_gpu_oom from model_state inside the function; stub the
    # module so this test stays dependency-light.
    fake_state = types.ModuleType("asr_mcp.core.model_state")
    fake_state.is_gpu_oom = lambda exc: False
    monkeypatch.setitem(sys.modules, "asr_mcp.core.model_state", fake_state)

    backend = object.__new__(WhisperBackend)
    backend.model = _FakeModel()
    backend.settings = types.SimpleNamespace(
        whisper_vad_filter=True,
        whisper_beam_size=5,
    )
    backend._device = "cpu"
    backend._compute_type = "int8"
    return backend


def _run(backend, language="hu", context="", pre_segmented=True):
    backend._run(
        np.zeros(16000, dtype=np.float32),
        language=language,
        context=context,
        progress_cb=None,
        pre_segmented=pre_segmented,
    )
    assert len(backend.model.calls) == 1
    return backend.model.calls[0]


def test_explicit_english_gets_the_style_anchor(monkeypatch):
    backend = _backend(monkeypatch)
    kwargs = _run(backend, language="en")
    assert kwargs["language"] == "en"
    assert kwargs["initial_prompt"] == STYLE_ANCHOR
    assert kwargs["vad_filter"] is False
    assert kwargs["condition_on_previous_text"] is False


def test_explicit_non_english_gets_no_english_anchor(monkeypatch):
    backend = _backend(monkeypatch)
    kwargs = _run(backend, language="hu")
    assert kwargs["language"] == "hu"
    assert "initial_prompt" not in kwargs


def test_auto_language_gets_no_anchor_before_detection(monkeypatch):
    backend = _backend(monkeypatch)
    kwargs = _run(backend, language="auto")
    assert kwargs["language"] is None
    assert "initial_prompt" not in kwargs


def test_caller_context_wins_for_any_language(monkeypatch):
    for language in ("hu", "en", "auto"):
        backend = _backend(monkeypatch)
        kwargs = _run(backend, language=language, context="  saját kontextus  ")
        assert kwargs["initial_prompt"] == "saját kontextus"


def test_file_decode_still_uses_anchor_for_english_only(monkeypatch):
    backend = _backend(monkeypatch)
    kwargs = _run(backend, language="en", pre_segmented=False)
    assert kwargs["initial_prompt"] == STYLE_ANCHOR
    assert kwargs["vad_filter"] is True
    assert kwargs["condition_on_previous_text"] is True

    backend = _backend(monkeypatch)
    kwargs = _run(backend, language="hu", pre_segmented=False)
    assert "initial_prompt" not in kwargs
    assert kwargs["vad_filter"] is True
    assert kwargs["condition_on_previous_text"] is True
