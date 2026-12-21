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
        self._sources: dict[str, AudioSource] = {}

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

    def stop(self, session_id: str) -> None:
        """End a debate early. The sentence being worked on is finished first."""
        source = self._sources.get(session_id)
        if getattr(source, "stop", None):
            source.stop()

    def live_status(self, session_id: str):
        """How loud the microphone is and how much it has heard, or None when playing a recording."""
        source = self._sources.get(session_id)
        if source is None or not hasattr(source, "level"):
            return None
        return {"level": round(source.level, 2), "heard_s": round(source.heard_s, 1)}

    def _play(self, session_id: str) -> None:
        session = self._setup.get(session_id)
        try:
            self._play_audio(session, session_id)
        except Exception as err:        # a missing or unreadable recording must not crash the app
            self._review.set_banner(session_id, f"The recording could not be played: {err}")
        finally:
            self._done[session_id] = True

    def _play_audio(self, session, session_id: str) -> None:
        source = self._audio_factory()
        self._sources[session_id] = source
        for chunk in source.chunks():
            try:
                segments = self._transcriber.transcribe(chunk, session.brief.key_terms, session_id)
            except Exception:
                self._review.set_banner(session_id, "Speech recognition is unavailable for part of "
                                        "the audio. The debate is still playing.")
                continue
            for segment in segments:
                self._bus.publish(Event(SEGMENT_READY, session_id, segment.segment_id,
                                        {"segment": segment}))
