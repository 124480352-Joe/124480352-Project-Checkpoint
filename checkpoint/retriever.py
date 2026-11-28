"""Retriever: searches the chosen sources for evidence about a claim.

All sources are searched at once. Each has a time limit, so one slow site cannot
hold up the rest: whatever comes back in time is used, and the result says which
sources answered, which timed out and which failed.
"""
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Sequence

from checkpoint.contracts import Claim, Evidence, EvidenceSource, RetrievalResult


class ParallelRetriever:
    def __init__(self, timeout_s: float = 2.0) -> None:
        self._timeout_s = timeout_s

    def retrieve(self, claim: Claim, sources: Sequence[EvidenceSource]) -> RetrievalResult:
        if not sources:
            return RetrievalResult(claim.claim_id, (), (), (), ())
        pool = ThreadPoolExecutor(max_workers=len(sources))
        futures = {pool.submit(s.search, claim): s.info.source_id for s in sources}
        done, not_done = wait(futures, timeout=self._timeout_s)
        pool.shutdown(wait=False, cancel_futures=True)

        answered, failed, found = [], [], []
        for future in futures:                  # in the order the sources were given, so results are repeatable
            if future not in done:
                continue
            source_id = futures[future]
            if future.exception() is not None:
                failed.append(source_id)
            else:
                answered.append(source_id)
                found.extend(future.result())
        timed_out = [futures[f] for f in not_done]
        return RetrievalResult(claim.claim_id, tuple(_rank(_dedupe(found))),
                               tuple(sorted(answered)), tuple(sorted(timed_out)),
                               tuple(sorted(failed)))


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
