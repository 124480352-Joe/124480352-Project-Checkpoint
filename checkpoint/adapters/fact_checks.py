"""Adapter: published fact-checks. Reads example records in the ClaimReview format."""
from pathlib import Path
from typing import Sequence

from checkpoint.adapters.base import build_evidence, keyword_match, load_records
from checkpoint.contracts import Claim, Evidence, SourceInfo


class FactChecksAdapter:
    def __init__(self, info: SourceInfo, data_file: Path) -> None:
        self.info = info
        self._records = load_records(data_file)

    def search(self, claim: Claim) -> Sequence[Evidence]:
        found = []
        for record in self._records:
            if record.get("@type") != "ClaimReview":
                continue            # ignore anything that is not a fact-check record
            if keyword_match(claim, record):
                found.append(build_evidence(record, self.info))
        return found
