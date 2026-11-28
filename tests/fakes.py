"""Test stand-ins that exist only for the tests. They can be told to fail,
be slow, or give a fixed answer, which the real parts cannot do on demand."""
import time
from typing import Sequence

from checkpoint.contracts import (Assessment, Brief, Claim, Evidence, RetrievalResult,
                                  Segment, SourceInfo)


def make_info(source_id="src", domain="site.example", kind="statistics") -> SourceInfo:
    return SourceInfo(source_id, source_id.upper(), domain, kind, True, "")


def make_evidence(evidence_id="E1", source_id="src", domain="site.example", text="Some text",
                  facts=(), published="2025-01-01") -> Evidence:
    return Evidence(evidence_id, source_id, domain, "Title " + evidence_id, text,
                    f"https://{domain}/{evidence_id}", published, "2025-02-01T00:00:00Z",
                    "hash" + evidence_id, tuple(facts))


def make_claim(text="Rents have doubled since 2020.", claim_id="c1", on_brief=True) -> Claim:
    return Claim(claim_id, "s1", "seg1", text, text, on_brief, "Speaker", 1.0)


def make_segment(text, segment_id="seg1", speaker="Candidate A") -> Segment:
    return Segment(segment_id, "s1", text, 0.0, 3.0, speaker)


def make_brief() -> Brief:
    return Brief("Test debate", ("housing", "transport"), ("rent", "bus fare"))


def make_retrieval(items: Sequence[Evidence], claim_id="c1", answered=("src",)) -> RetrievalResult:
    return RetrievalResult(claim_id, tuple(items), tuple(answered), (), ())


class FixedSource:
    """A source that always returns the evidence it was given."""
    def __init__(self, info: SourceInfo, items=()):
        self.info = info
        self._items = list(items)

    def search(self, claim):
        return list(self._items)


class SlowSource(FixedSource):
    def __init__(self, info, items=(), delay=1.0):
        super().__init__(info, items)
        self._delay = delay

    def search(self, claim):
        time.sleep(self._delay)
        return list(self._items)


class BrokenSource(FixedSource):
    def search(self, claim):
        raise RuntimeError("the site returned an error")


class FakeLlm:
    """Gives a fixed answer and keeps every prompt it was sent."""
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def complete_json(self, system, user):
        self.calls.append((system, user))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class FailingVerifier:
    def assess(self, claim, retrieval, sources):
        raise RuntimeError("the language model service timed out")


class FailingDetector:
    def detect(self, segment, brief):
        raise RuntimeError("the language model service timed out")


class FailingTranscriber:
    def transcribe(self, chunk, key_terms, session_id):
        raise RuntimeError("speech model crashed")
