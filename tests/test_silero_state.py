"""Silero's recurrent ``stateN`` output must be fed back frame to frame.

The shipped ONNX model has inputs ``input``, ``state``, ``sr`` and **two**
outputs: ``output`` and ``stateN`` (shape 2x1x128).  Both live drivers used to
update their state only when ``len(outputs) >= 3``, so the real v5 session ran
stateless -- every 32 ms frame was scored with a zero hidden state.  On the
Hungarian podcast this dropped the mean speech probability from 0.67 to 0.40;
combined with the browser worklet's input levelling, the live speech gate then
rejected 334/773 real-speech turns instead of 50/773.

The fakes deliberately model the REAL 2-output shape and record what they are
handed, so a regression to the ``>= 3`` branch fails here instead of silently
returning to stateless scoring.
"""

import numpy as np
import pytest

from asr_mcp.streaming.speech_gate import probe_speech


class _StatefulVad:
    """Real-Silero-shaped fake: 2 outputs, distinct state each call."""

    def __init__(self):
        self.seen_states = []

    def get_inputs(self):
        return [
            type("I", (), {"name": n})()
            for n in ("input", "state", "sr")
        ]

    def run(self, _out, feed):
        self.seen_states.append(np.asarray(feed["state"]).copy())
        n = len(self.seen_states)
        next_state = np.full((2, 1, 128), float(n), dtype=np.float32)
        return [np.array([[0.9]], dtype=np.float32), next_state]


def test_probe_speech_feeds_stateN_back_into_the_next_frame():
    vad = _StatefulVad()
    mean, ratio = probe_speech(np.zeros(16000, np.float32), vad)
    assert mean == pytest.approx(0.9)
    assert ratio == pytest.approx(1.0)
    assert len(vad.seen_states) > 1, "expected more than one 512-sample frame"
    # Frame 1 starts from zeros; frame 2 must receive frame 1's stateN.
    assert np.all(vad.seen_states[0] == 0.0)
    assert np.all(vad.seen_states[1] == 1.0)
    assert np.all(vad.seen_states[2] == 2.0)


def test_run_vad_onnx_feeds_stateN_back_into_the_next_frame():
    from asr_mcp.speaker.vad import run_vad_onnx

    class _Waveform:
        def dim(self):
            return 1

        def numpy(self):
            return np.zeros(512 * 4, dtype=np.float32)

    vad = _StatefulVad()
    run_vad_onnx(_Waveform(), vad, sample_rate=16000)
    assert len(vad.seen_states) >= 2
    assert np.all(vad.seen_states[0] == 0.0)
    assert np.all(vad.seen_states[1] == 1.0)
