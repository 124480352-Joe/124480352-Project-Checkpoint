"""The shared data types and the interfaces between components.

Every component talks to its neighbours only through the interfaces in this
file. If you want to know what one part promises to the others, look here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, Optional, Protocol, Sequence

# Verdicts a card can carry
SUPPORTED = "Supported"
CONTRADICTED = "Contradicted"
NOT_ENOUGH = "Not enough evidence"
VERDICTS = (SUPPORTED, CONTRADICTED, NOT_ENOUGH)

# Card status values
STATUS_CHECKING = "checking"
STATUS_CHECKED = "checked"
STATUS_UNAVAILABLE = "check_unavailable"

# Names of the five kinds of message on the event bus
SESSION_CONFIGURED = "session.configured"
SEGMENT_READY = "segment.ready"
CLAIM_DETECTED = "claim.detected"
EVIDENCE_READY = "evidence.ready"
ASSESSMENT_READY = "assessment.ready"
EVENT_NAMES = (SESSION_CONFIGURED, SEGMENT_READY, CLAIM_DETECTED,
               EVIDENCE_READY, ASSESSMENT_READY)


# ---------------------------------------------------------------- data types

@dataclass(frozen=True)
class Brief:
    title: str
    topics: tuple[str, ...]
    key_terms: tuple[str, ...]


@dataclass(frozen=True)
class Session:
    session_id: str
    brief: Brief
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class SourceInfo:
    source_id: str
    name: str
    domain: str          # the one website this source may be searched on
    kind: str            # statistics, documents or fact-checks
    primary: bool
    description: str = ""


@dataclass(frozen=True)
class AudioChunk:
    index: int
    start_s: float
    end_s: float
    data: bytes
    final: bool = False      # True for the last chunk of a recording


@dataclass(frozen=True)
class Segment:
    """A piece of transcript: one spoken sentence with its timing."""
    segment_id: str
    session_id: str
    text: str
    start_s: float
    end_s: float
    speaker: str = ""


@dataclass(frozen=True)
class Claim:
    claim_id: str
    session_id: str
    segment_id: str
    original_text: str
    text: str            # rewritten so it makes sense on its own
    on_brief: bool
    speaker: str = ""
    start_s: float = 0.0


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    source_id: str
    domain: str
    title: str
    text: str
    url: str
    published: str
    retrieved_at: str
    content_hash: str
    facts: tuple[dict, ...] = ()   # structured figures, used by the stand-in verifier


@dataclass(frozen=True)
class RetrievalResult:
    claim_id: str
    evidence: tuple[Evidence, ...]
    answered: tuple[str, ...]      # source ids that replied in time
    timed_out: tuple[str, ...]
    failed: tuple[str, ...]


@dataclass(frozen=True)
class Assessment:
    claim_id: str
    verdict: str
    reason: str
    cited_evidence_ids: tuple[str, ...]
    confidence: float
    sources_checked: tuple[str, ...]   # source ids that were searched
    status: str = STATUS_CHECKED


@dataclass(frozen=True)
class Event:
    name: str
    session_id: str
    correlation_id: str    # ties together every message about the same claim
    payload: dict = field(default_factory=dict)


# ---------------------------------------------------------------- interfaces

class AudioSource(Protocol):
    def chunks(self) -> Iterator[AudioChunk]:
        """Give the debate audio as a steady series of short chunks."""


class Transcriber(Protocol):
    def transcribe(self, chunk: AudioChunk, key_terms: Sequence[str],
                   session_id: str) -> Sequence[Segment]:
        """Turn one audio chunk into timed pieces of text."""


class ClaimDetector(Protocol):
    def detect(self, segment: Segment, brief: Brief) -> Sequence[Claim]:
        """Pick out the claims worth checking in a piece of transcript."""


class EvidenceSource(Protocol):
    info: SourceInfo

    def search(self, claim: Claim) -> Sequence[Evidence]:
        """Look for evidence about a claim in this one source."""


class SourceRegistry(Protocol):
    def catalogue(self) -> Sequence[SourceInfo]:
        """Every source a journalist can choose from."""

    def resolve(self, source_ids: Iterable[str]) -> Sequence[EvidenceSource]:
        """Only the chosen sources, ready to search. Unknown ids are refused."""


class Retriever(Protocol):
    def retrieve(self, claim: Claim,
                 sources: Sequence[EvidenceSource]) -> RetrievalResult:
        """Search the chosen sources and merge what comes back."""


class Verifier(Protocol):
    def assess(self, claim: Claim, retrieval: RetrievalResult,
               sources: Sequence[SourceInfo]) -> Assessment:
        """Suggest a verdict for the claim, using only the evidence given."""


class SetupStore(Protocol):
    def save(self, session: Session) -> None: ...
    def get(self, session_id: str) -> Optional[Session]: ...


class ReviewStore(Protocol):
    def save_card(self, session: Session, claim: Claim,
                  retrieval: Optional[RetrievalResult],
                  assessment: Assessment) -> str: ...
    def list_cards(self, session_id: str) -> list[dict]: ...
    def get_card(self, card_id: str) -> Optional[dict]: ...
    def mark_evidence_opened(self, card_id: str) -> None: ...
    def decide(self, card_id: str, decision: str, note: str = "",
               edited_verdict: str = "") -> dict: ...
    def set_banner(self, session_id: str, text: str) -> None: ...
    def get_banner(self, session_id: str) -> str: ...


class LlmClient(Protocol):
    def complete_json(self, system: str, user: str) -> dict:
        """Send a prompt to a language model and get a parsed JSON answer."""
