"""Post-ASR segment merging: segments break on audio gaps, not turn caps.

TurnCoalescer still feeds ASR short turns (bounded by max_merge_sec) for
fluent decoding. SegmentMerger then groups the decoder's transcript messages
into persisted segments: a gap shorter than ``merge_gap_sec`` merges them, while
a real pause at or above that gap starts the next segment.
"""

import pytest

from asr_mcp.streaming.segment_merger import SegmentMerger


def msg(start, end, text, speaker="You", channel=0, confidence=0.9):
    return {
        "type": "transcript",
        "text": text,
        "speaker": speaker,
        "channel": channel,
        "start": start,
        "end": end,
        "duration": round(end - start, 2),
        "confidence": confidence,
        "inference_time_sec": 0.5,
        "tokens_generated": 3,
    }


def test_short_gap_merges_text_and_span():
    m = SegmentMerger(2.0)
    assert m.push(msg(0.0, 5.0, "first part")) == []
    assert m.push(msg(5.5, 11.0, "second part")) == []
    out = m.flush()
    assert len(out) == 1
    merged = out[0]
    assert merged["text"] == "first part second part"
    assert merged["start"] == pytest.approx(0.0)
    assert merged["end"] == pytest.approx(11.0)
    assert merged["duration"] == pytest.approx(11.0)
    assert merged["inference_time_sec"] == pytest.approx(1.0)
    assert merged["tokens_generated"] == 6


def test_gap_at_or_above_threshold_starts_the_next_segment():
    m = SegmentMerger(2.0)
    assert m.push(msg(0.0, 5.0, "first")) == []
    out = m.push(msg(7.0, 9.0, "second"))     # gap == 2.0 exactly
    assert len(out) == 1
    assert out[0]["text"] == "first"
    assert out[0]["end"] == pytest.approx(5.0)
    pending = m.flush()
    assert len(pending) == 1 and pending[0]["text"] == "second"


def test_different_speaker_or_channel_splits():
    m = SegmentMerger(2.0)
    m.push(msg(0.0, 5.0, "mic", speaker="You", channel=0))
    out = m.push(msg(5.2, 8.0, "other", speaker="Ana", channel=0))
    assert len(out) == 1 and out[0]["text"] == "mic"
    out = m.push(msg(8.2, 10.0, "speaker ch", speaker="Ana", channel=1))
    assert len(out) == 1 and out[0]["text"] == "other"


def test_poll_uses_the_audio_end_when_given():
    m = SegmentMerger(2.0)
    m.push(msg(0.0, 5.0, "held"), audio_end_sec=4.5)
    assert m.pending_audio_end_sec == pytest.approx(4.5)
    out = m.poll(now_sec=6.4)
    assert out == []
    out = m.poll(now_sec=6.6)
    assert len(out) == 1


def test_poll_holds_when_a_later_speech_starts_inside_the_gap():
    m = SegmentMerger(2.0)
    m.push(msg(0.0, 5.0, "held"))
    assert m.poll(now_sec=20.0, next_speech_start_sec=6.0) == []
    # the later speech's transcript will merge when worker.push arrives


def test_poll_flushes_when_the_next_speech_starts_at_or_after_the_gap():
    m = SegmentMerger(2.0)
    m.push(msg(0.0, 5.0, "held"))
    out = m.poll(now_sec=20.0, next_speech_start_sec=7.0)
    assert len(out) == 1
    assert out[0]["text"] == "held"


def test_poll_flushes_after_plain_silence():
    m = SegmentMerger(2.0)
    m.push(msg(0.0, 5.0, "held"))
    assert m.poll(now_sec=6.9) == []
    out = m.poll(now_sec=7.1)
    assert len(out) == 1
    assert m.poll(now_sec=20.0) == []
