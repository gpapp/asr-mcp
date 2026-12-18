"""Post-ASR segment merging: break segments on pauses, not turn length caps.

The pre-ASR ``TurnCoalescer`` keeps ASR inputs short (bounded by
``max_merge_sec``) so decoding stays fluent.  Persisted/displayed segments have
a different rule: adjacent transcript messages belong to the same segment until
the audio gap between them reaches ``merge_gap_sec`` (2s), regardless of how
many short ASR turns it took to produce them.  This class holds that pending
segment; ``push`` merges a message across a short gap or returns the finished
segment, while ``poll``/``flush`` release it on silence or end-of-stream.
"""

from __future__ import annotations

from typing import Optional


class SegmentMerger:
    """Merge consecutive transcript messages whose audio gap is under the threshold."""

    def __init__(self, gap_sec: float = 2.0):
        self.gap_sec = max(0.0, float(gap_sec))
        self._pending: Optional[dict] = None
        self._pending_audio_end: Optional[float] = None

    @property
    def has_pending(self) -> bool:
        return self._pending is not None

    @property
    def pending_audio_end_sec(self) -> Optional[float]:
        """True audio-timeline end of the pending segment's source turn(s)."""
        return self._pending_audio_end

    @staticmethod
    def _number(value, default=0.0) -> float:
        try:
            if value is None:
                return float(default)
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    @classmethod
    def _text(cls, left, right) -> str:
        a = str(left or "").strip()
        b = str(right or "").strip()
        if not a:
            return b
        if not b:
            return a
        return a + " " + b

    @classmethod
    def _merge(cls, current: dict, incoming: dict) -> dict:
        merged = dict(current)
        merged["text"] = cls._text(current.get("text"), incoming.get("text"))
        start = min(cls._number(current.get("start")),
                    cls._number(incoming.get("start")))
        end = max(cls._number(current.get("end")),
                  cls._number(incoming.get("end")))
        merged["start"] = round(start, 2)
        merged["end"] = round(end, 2)
        merged["duration"] = round(max(0.0, end - start), 2)
        merged["inference_time_sec"] = round(
            cls._number(current.get("inference_time_sec"))
            + cls._number(incoming.get("inference_time_sec")), 3)
        merged["tokens_generated"] = int(
            current.get("tokens_generated") or 0
        ) + int(incoming.get("tokens_generated") or 0)

        wa = max(cls._number(current.get("duration")), 0.0) or 1.0
        wb = max(cls._number(incoming.get("duration")), 0.0) or 1.0
        for key, digits in (
            ("confidence", 3),
            ("rms", 5),
            ("speaker_confidence", 3),
            ("edge_trimmed_sec", 3),
        ):
            if key in current or key in incoming:
                value = (
                    cls._number(current.get(key)) * wa
                    + cls._number(incoming.get(key)) * wb
                ) / (wa + wb)
                merged[key] = round(value, digits)
        if "end_reason" in incoming:
            merged["end_reason"] = incoming["end_reason"]
        return merged

    def _can_merge(self, current: dict, incoming: dict) -> bool:
        if current.get("speaker") != incoming.get("speaker"):
            return False
        if current.get("channel") != incoming.get("channel"):
            return False
        gap = self._number(incoming.get("start")) - self._number(current.get("end"))
        return gap < self.gap_sec

    def _take(self) -> dict:
        out = self._pending
        self._pending = None
        self._pending_audio_end = None
        return out

    def push(self, msg: dict, audio_end_sec: Optional[float] = None) -> list:
        """Offer a transcript message; return finished segments to emit now.

        ``audio_end_sec`` is the turn's true audio-timeline end, which can be
        earlier than the stored message's rounded ``end`` (trimmed post-roll).
        """
        if not isinstance(msg, dict) or msg.get("type") != "transcript":
            ready = self.flush()
            if isinstance(msg, dict):
                ready.append(msg)
            return ready
        end_sec = (self._number(audio_end_sec)
                   if audio_end_sec is not None
                   else self._number(msg.get("end")))
        if self._pending is None:
            self._pending = dict(msg)
            self._pending_audio_end = end_sec
            return []
        if self._can_merge(self._pending, msg):
            self._pending = self._merge(self._pending, msg)
            current = (self._pending_audio_end
                       if self._pending_audio_end is not None
                       else self._number(msg.get("end")))
            self._pending_audio_end = max(current, end_sec)
            return []
        ready = [self._take()]
        self._pending = dict(msg)
        self._pending_audio_end = end_sec
        return ready

    def flush(self) -> list:
        """Release the pending segment (end-of-stream / pause)."""
        if self._pending is None:
            return []
        return [self._take()]

    def poll(self, now_sec: float,
             next_speech_start_sec: Optional[float] = None) -> list:
        """Release a held segment once a full real pause has passed.

        ``next_speech_start_sec`` is the earliest speech start after the
        pending turn (from closed raw turns or the currently open utterance).
        A start within the gap means the next word will merge, so hold; a
        start at/after the gap is a real boundary, so release now.  With no
        later speech, release after ``gap_sec`` of audio silence.
        """
        if self._pending is None:
            return []
        end = (self._pending_audio_end
               if self._pending_audio_end is not None
               else self._number(self._pending.get("end")))
        if next_speech_start_sec is not None:
            if self._number(next_speech_start_sec) - end >= self.gap_sec:
                return [self._take()]
            return []
        if self._number(now_sec) - end < self.gap_sec:
            return []
        return [self._take()]
