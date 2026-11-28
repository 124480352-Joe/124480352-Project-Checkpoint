"""Pipeline: connects the stages through the event bus.

Each stage announces its result on the bus and the next stage picks it up. The
stages never call each other directly, so a slow or failing stage delays one
claim, not the whole transcript.

    segment.ready -> Claim Detector -> claim.detected -> Retriever
    -> evidence.ready -> Verifier -> assessment.ready -> Review Service
"""
import threading
from typing import Optional

from checkpoint.contracts import (ASSESSMENT_READY, CLAIM_DETECTED, EVIDENCE_READY,
                                  NOT_ENOUGH, SEGMENT_READY, STATUS_CHECKING,
                                  STATUS_UNAVAILABLE, Assessment, ClaimDetector, Event,
                                  Retriever, ReviewStore, SetupStore, SourceRegistry, Verifier)


class TranscriptLog:
    """The transcript shown on the live screen, kept in memory."""

    def __init__(self) -> None:
        self._lines: dict[str, list[dict]] = {}
        self._lock = threading.Lock()

    def add(self, segment) -> None:
        with self._lock:
            self._lines.setdefault(segment.session_id, []).append(
                {"segment_id": segment.segment_id, "speaker": segment.speaker,
                 "text": segment.text, "start_s": segment.start_s})

    def lines(self, session_id: str) -> list[dict]:
        with self._lock:
            return list(self._lines.get(session_id, []))


class Pipeline:
    def __init__(self, bus, setup_store: SetupStore, registry: SourceRegistry,
                 detector: ClaimDetector, retriever: Retriever, verifier: Verifier,
                 review: ReviewStore, transcript: Optional[TranscriptLog] = None) -> None:
        self._bus = bus
        self._setup = setup_store
        self._registry = registry
        self._detector = detector
        self._retriever = retriever
        self._verifier = verifier
        self._review = review
        self.transcript = transcript or TranscriptLog()
        bus.subscribe(SEGMENT_READY, self._on_segment)
        bus.subscribe(CLAIM_DETECTED, self._on_claim)
        bus.subscribe(EVIDENCE_READY, self._on_evidence)
        bus.subscribe(ASSESSMENT_READY, self._on_assessment)

    # ---- stage 1: transcript sentence -> claims
    def _on_segment(self, event: Event) -> None:
        segment = event.payload["segment"]
        session = self._setup.get(event.session_id)
        self.transcript.add(segment)
        if session is None:
            return
        try:
            claims = self._detector.detect(segment, session.brief)
        except Exception:
            self._review.set_banner(event.session_id, "Claim detection is unavailable. "
                                    "The transcript is still running, but new claims are not being picked up.")
            return
        for claim in claims:
            placeholder = Assessment(claim.claim_id, "", "", (), 0.0, (), STATUS_CHECKING)
            self._review.save_card(session, claim, None, placeholder)
            self._bus.publish(Event(CLAIM_DETECTED, event.session_id, claim.claim_id, {"claim": claim}))

    # ---- stage 2: claim -> evidence from the chosen sources
    def _on_claim(self, event: Event) -> None:
        claim = event.payload["claim"]
        session = self._setup.get(event.session_id)
        try:
            sources = self._registry.resolve(session.source_ids)
            retrieval = self._retriever.retrieve(claim, sources)
        except Exception:
            self._unavailable(event, claim, "Evidence search is unavailable.")
            return
        slow = list(retrieval.timed_out) + list(retrieval.failed)
        if slow:
            self._review.set_banner(event.session_id, "No reply in time from: " + ", ".join(slow)
                                    + ". Affected claims were checked against the other sources only.")
        self._bus.publish(Event(EVIDENCE_READY, event.session_id, claim.claim_id,
                                {"claim": claim, "retrieval": retrieval, "sources": sources}))

    # ---- stage 3: claim + evidence -> suggested verdict
    def _on_evidence(self, event: Event) -> None:
        claim, retrieval = event.payload["claim"], event.payload["retrieval"]
        infos = [s.info for s in event.payload["sources"]]
        try:
            assessment = self._verifier.assess(claim, retrieval, infos)
        except Exception:
            self._review.set_banner(event.session_id, "The checking service is unavailable. Affected claims "
                                    "show \"Check unavailable\". The transcript is still running.")
            assessment = Assessment(claim.claim_id, NOT_ENOUGH, "Check unavailable.", (), 0.0,
                                    tuple(retrieval.answered), STATUS_UNAVAILABLE)
        self._bus.publish(Event(ASSESSMENT_READY, event.session_id, claim.claim_id,
                                {"claim": claim, "retrieval": retrieval, "assessment": assessment}))

    # ---- stage 4: store the finished card
    def _on_assessment(self, event: Event) -> None:
        session = self._setup.get(event.session_id)
        self._review.save_card(session, event.payload["claim"], event.payload["retrieval"],
                               event.payload["assessment"])

    def _unavailable(self, event: Event, claim, banner: str) -> None:
        self._review.set_banner(event.session_id, banner + " Affected claims show \"Check unavailable\".")
        assessment = Assessment(claim.claim_id, NOT_ENOUGH, "Check unavailable.", (), 0.0, (),
                                STATUS_UNAVAILABLE)
        self._bus.publish(Event(ASSESSMENT_READY, event.session_id, claim.claim_id,
                                {"claim": claim, "retrieval": None, "assessment": assessment}))
