"""Adapter: council documents. Keyword search over example document pages."""
from pathlib import Path
from typing import Sequence

from checkpoint.adapters.base import build_evidence, keyword_match, load_records
from checkpoint.contracts import Claim, Evidence, SourceInfo


class CouncilDocumentsAdapter:
    def __init__(self, info: SourceInfo, data_file: Path) -> None:
        self.info = info
        self._records = load_records(data_file)

    def search(self, claim: Claim) -> Sequence[Evidence]:
        return [build_evidence(r, self.info) for r in self._records if keyword_match(claim, r)]
