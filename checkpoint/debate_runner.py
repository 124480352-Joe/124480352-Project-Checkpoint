"""Plays a debate: takes audio chunks from Audio Ingest, turns them into text
with the Transcriber and announces each sentence on the event bus."""
import threading
from typing import Callable

from checkpoint.contracts import SEGMENT_READY, AudioSource, Event, SetupStore, Transcriber


class DebateRunner:
    def __init__(self, bus, setup_store: SetupStore, audio_factory: Callable[[], AudioSource],
                 transcriber: Transcriber, review) -> None:
        self._bus = bus
        self._setup = setup_store
        self._audio_factory = audio_factory
        self._transcriber = transcriber
        self._review = review
        self._threads: dict[str, threading.Thread] = {}
        self._done: dict[str, bool] = {}

    def start(self, session_id: str, wait: bool = False) -> None:
        session = self._setup.get(session_id)
        if session is None:
            raise KeyError(session_id)
        if session_id in self._threads:
            return                  # already running or finished
        self._done[session_id] = False
        thread = threading.Thread(target=self._play, args=(session_id,), daemon=True)
        self._threads[session_id] = thread
        thread.start()
        if wait:
            thread.join()

    def is_finished(self, session_id: str) -> bool:
        return self._done.get(session_id, False)

    def _play(self, session_id: str) -> None:
        session = self._setup.get(session_id)
        try:
            for chunk in self._audio_factory().chunks():
                try:
                    segments = self._transcriber.transcribe(chunk, session.brief.key_terms, session_id)
                except Exception:
                    self._review.set_banner(session_id, "Speech recognition is unavailable for part of "
                                            "the audio. The debate is still playing.")
                    continue
                for segment in segments:
                    self._bus.publish(Event(SEGMENT_READY, session_id, segment.segment_id,
                                            {"segment": segment}))
        finally:
            self._done[session_id] = True
