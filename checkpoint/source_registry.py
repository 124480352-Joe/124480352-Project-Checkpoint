"""Source Registry: the catalogue of sources a journalist can choose from.

It only hands out the sources chosen for a debate. A source that was not chosen
is never set up, so it cannot be searched by mistake.
"""
import json
from pathlib import Path
from typing import Iterable, Sequence

from checkpoint.contracts import EvidenceSource, SourceInfo


class UnknownSourceError(ValueError):
    pass


class ConfigSourceRegistry:
    """Reads the list of sources from a settings file (catalogue.json)."""

    def __init__(self, catalogue_path: Path, adapters: dict[str, EvidenceSource]) -> None:
        raw = json.loads(Path(catalogue_path).read_text(encoding="utf-8"))
        self._infos = [SourceInfo(**item) for item in raw]
        self._adapters = adapters
        for info in self._infos:
            if info.source_id not in adapters:
                raise ValueError(f"no adapter for source {info.source_id}")

    def catalogue(self) -> Sequence[SourceInfo]:
        return list(self._infos)

    def resolve(self, source_ids: Iterable[str]) -> Sequence[EvidenceSource]:
        chosen, seen = [], set()
        for source_id in source_ids:
            if source_id not in self._adapters:
                raise UnknownSourceError(source_id)
            if source_id in seen:
                continue            # the same source ticked twice counts once
            seen.add(source_id)
            chosen.append(self._adapters[source_id])
        return chosen
