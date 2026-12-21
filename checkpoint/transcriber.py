"""Transcriber: turns each audio chunk into text with timestamps.

WhisperTranscriber is the real speech recognition model (open source, runs on
this computer, no key and no cost). The default demo can still use the stand-in
in standins/scripted_transcriber.py, chosen with CHECKPOINT_TRANSCRIBER.
"""
import uuid
from typing import Sequence

from checkpoint.contracts import AudioChunk, Segment

NO_SPEECH_LIMIT = 0.6       # a piece the model thinks is probably not speech is dropped
SAMPLE_RATE = 16000
HOLD_BACK_S = 0.5           # speech that runs to the very end of a chunk may be cut off mid-sentence
MAX_CARRY_S = 20.0          # but never wait for more than this much audio


class WhisperTranscriber:
    """Whisper-class model, run with the faster-whisper library.

    Needs `pip install faster-whisper`. The model is downloaded once, the first
    time it runs, and is then kept on the computer. Speakers are not told apart:
    every piece of text is labelled with an empty speaker (see the deviation log).

    Chunks are cut at fixed times, which can split a sentence in two. To avoid
    that, any speech that reaches the end of a chunk is held back and joined to
    the start of the next chunk before it is turned into text."""

    def __init__(self, model_size: str = "base") -> None:
        from faster_whisper import WhisperModel        # imported here so the rest runs without it
        self._model = WhisperModel(model_size, device="cpu", compute_type="int8")
        self._carry: dict[str, tuple[float, bytes]] = {}     # session -> (start time, audio held back)

    def transcribe(self, chunk: AudioChunk, key_terms: Sequence[str],
                   session_id: str) -> Sequence[Segment]:
        import numpy as np
        start_s, held = self._carry.pop(session_id, (chunk.start_s, b""))
        pcm = held + chunk.data
        audio = np.frombuffer(pcm, dtype=np.int16).astype("float32") / 32768.0
        total_s = len(audio) / SAMPLE_RATE
        hint = ", ".join(key_terms) if key_terms else None   # key terms help with hard words
        # vad_filter skips silence, where speech models are known to invent words
        pieces, _ = self._model.transcribe(audio, initial_prompt=hint, vad_filter=True,
                                           condition_on_previous_text=False)
        segments, hold_from = [], None
        for piece in pieces:
            text = piece.text.strip()
            if not text or getattr(piece, "no_speech_prob", 0.0) > NO_SPEECH_LIMIT:
                continue
            if hold_from is None and not chunk.final and piece.end > total_s - HOLD_BACK_S \
                    and total_s - piece.start <= MAX_CARRY_S:
                hold_from = piece.start         # this piece, and anything after it, waits for more audio
            if hold_from is not None:
                continue
            segments.append(Segment(uuid.uuid4().hex[:8], session_id, text,
                                    start_s + piece.start, start_s + piece.end))
        if hold_from is not None:
            self._carry[session_id] = (start_s + hold_from, pcm[int(hold_from * SAMPLE_RATE) * 2:])
        return segments
