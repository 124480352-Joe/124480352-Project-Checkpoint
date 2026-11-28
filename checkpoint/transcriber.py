"""Transcriber: turns each audio chunk into text with timestamps.

WhisperTranscriber is the real speech recognition model. It is written but not
used in this deliverable: the demo uses the stand-in in standins/scripted_transcriber.py.
"""
import uuid
from typing import Sequence

from checkpoint.contracts import AudioChunk, Segment


class WhisperTranscriber:
    """Open-source Whisper-class model, run on the team's own machine.

    Needs `pip install faster-whisper`. Not run in D2 (see the deviation log)."""

    def __init__(self, model_size: str = "base") -> None:
        from faster_whisper import WhisperModel        # imported here so the rest runs without it
        self._model = WhisperModel(model_size)

    def transcribe(self, chunk: AudioChunk, key_terms: Sequence[str],
                   session_id: str) -> Sequence[Segment]:
        import numpy as np
        audio = np.frombuffer(chunk.data, dtype=np.int16).astype("float32") / 32768.0
        hint = ", ".join(key_terms) if key_terms else None   # key terms help with hard words
        pieces, _ = self._model.transcribe(audio, initial_prompt=hint)
        segments = []
        for piece in pieces:
            text = piece.text.strip()
            if text:
                segments.append(Segment(uuid.uuid4().hex[:8], session_id, text,
                                        chunk.start_s + piece.start, chunk.start_s + piece.end))
        return segments
