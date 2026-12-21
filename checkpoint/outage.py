"""Outage switch: lets you break one part on purpose, to show the app copes.

Used for the failure demo and the failure tests. Each wrapper passes calls
straight through until its part is switched off, then behaves the way a real
failure would: the speech, claim and checking parts raise an error, and a
source goes silent for longer than its time limit.

Nothing here changes the normal behaviour. With every switch off it is invisible.
"""
import threading
import time
from typing import Sequence

COMPONENTS = ("transcriber", "detector", "verifier", "sources")


class SimulatedOutage(RuntimeError):
    """Raised by a part that has been switched off on purpose."""


class OutageSwitch:
    def __init__(self, initially_off: Sequence[str] = ()) -> None:
        self._off: set[str] = set()
        self._lock = threading.Lock()
        for name in initially_off:
            self.set(name, True)

    def set(self, component: str, broken: bool) -> None:
        if component not in COMPONENTS:
            raise ValueError(f"unknown part {component!r}; choose from {', '.join(COMPONENTS)}")
        with self._lock:
            (self._off.add if broken else self._off.discard)(component)

    def is_broken(self, component: str) -> bool:
        with self._lock:
            return component in self._off

    def broken(self) -> list[str]:
        with self._lock:
            return sorted(self._off)


def parse_outages(text: str) -> list[str]:
    """Read a comma separated list such as "verifier,sources" (from an environment variable)."""
    return [part.strip() for part in (text or "").split(",") if part.strip()]


class OutageTranscriber:
    def __init__(self, inner, switch: OutageSwitch) -> None:
        self._inner, self._switch = inner, switch

    def transcribe(self, chunk, key_terms, session_id):
        if self._switch.is_broken("transcriber"):
            raise SimulatedOutage("speech recognition switched off")
        return self._inner.transcribe(chunk, key_terms, session_id)


class OutageDetector:
    def __init__(self, inner, switch: OutageSwitch) -> None:
        self._inner, self._switch = inner, switch

    def detect(self, segment, brief):
        if self._switch.is_broken("detector"):
            raise SimulatedOutage("claim detection switched off")
        return self._inner.detect(segment, brief)


class OutageVerifier:
    def __init__(self, inner, switch: OutageSwitch) -> None:
        self._inner, self._switch = inner, switch

    def assess(self, claim, retrieval, sources):
        if self._switch.is_broken("verifier"):
            raise SimulatedOutage("the checking service switched off")
        return self._inner.assess(claim, retrieval, sources)


class OutageSource:
    """Wraps one evidence source. When "sources" is switched off it answers too slowly."""

    def __init__(self, inner, switch: OutageSwitch, stall_s: float = 6.0) -> None:
        self._inner, self._switch, self._stall_s = inner, switch, stall_s
        self.info = inner.info

    def search(self, claim):
        if self._switch.is_broken("sources"):
            time.sleep(self._stall_s)
        return self._inner.search(claim)
