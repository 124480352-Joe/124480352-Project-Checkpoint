"""Retriever: searches the chosen sources for evidence about a claim.

All sources are searched at once. Each has a time limit, so one slow site cannot
hold up the rest: whatever comes back in time is used, and the result says which
sources answered, which timed out and which failed.
"""
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Sequence

from checkpoint.contracts import Claim, Evidence, EvidenceSource, RetrievalResult


class ParallelRetriever:
    """Searches the chosen sources at the same time.

    A source that is too slow or gives an error is tried once more (retries=1),
    because a busy site often answers the second time. A source that still fails
    is reported, never hidden."""

    def __init__(self, timeout_s: float = 2.0, retries: int = 0) -> None:
        self._timeout_s = timeout_s
        self._retries = retries
        self._lock = threading.Lock()
        self.requests = 0       # searches sent to sources so far (shown on the live page)
        self.retried = 0        # of those, how many were second tries

    def retrieve(self, claim: Claim, sources: Sequence[EvidenceSource]) -> RetrievalResult:
        if not sources:
            return RetrievalResult(claim.claim_id, (), (), (), ())
        outcome: dict[str, tuple] = {}              # source_id -> ("ok", items) | ("failed",) | ("timeout",)
        pending = list(sources)
        for attempt in range(self._retries + 1):
            if not pending:
                break
            with self._lock:
                self.requests += len(pending)
                self.retried += len(pending) if attempt else 0
            outcome.update(self._try_once(claim, pending))
            pending = [s for s in pending if outcome[s.info.source_id][0] != "ok"]

        found = []
        for source in sources:                      # in the order the sources were given, so results are repeatable
            result = outcome[source.info.source_id]
            if result[0] == "ok":
                found.extend(result[1])
        answered = [i for i, r in outcome.items() if r[0] == "ok"]
        failed = [i for i, r in outcome.items() if r[0] == "failed"]
        timed_out = [i for i, r in outcome.items() if r[0] == "timeout"]
        return RetrievalResult(claim.claim_id, tuple(_rank(_dedupe(found))),
                               tuple(sorted(answered)), tuple(sorted(timed_out)),
                               tuple(sorted(failed)))

    def _try_once(self, claim: Claim, sources: Sequence[EvidenceSource]) -> dict:
        pool = ThreadPoolExecutor(max_workers=len(sources))
        futures = {pool.submit(s.search, claim): s.info.source_id for s in sources}
        done, _ = wait(futures, timeout=self._timeout_s)
        pool.shutdown(wait=False, cancel_futures=True)
        result = {}
        for future, source_id in futures.items():
            if future not in done:
                result[source_id] = ("timeout",)
            elif future.exception() is not None:
                result[source_id] = ("failed",)
            else:
                result[source_id] = ("ok", list(future.result()))
        return result


def _dedupe(items: Sequence[Evidence]) -> list[Evidence]:
    """Keep the first item for each content fingerprint."""
    seen, out = set(), []
    for item in items:
        if item.content_hash not in seen:
            seen.add(item.content_hash)
            out.append(item)
    return out


def _rank(items: list[Evidence]) -> list[Evidence]:
    """Newest first, so the most recent evidence is shown at the top."""
    return sorted(items, key=lambda e: e.published, reverse=True)
