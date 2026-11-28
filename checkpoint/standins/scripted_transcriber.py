"""Stand-in Transcriber: gives the pre-written transcript for each audio chunk."""
import json
from pathlib import Path
from typing import Sequence

from checkpoint.contracts import AudioChunk, Segment


class ScriptedTranscriber:
    def __init__(self, script_path: Path) -> None:
        data = json.loads(Path(script_path).read_text(encoding="utf-8"))
        self._lines = data["lines"]

    def transcribe(self, chunk: AudioChunk, key_terms: Sequence[str],
                   session_id: str) -> Sequence[Segment]:
        out = []
        for line in self._lines:
            if chunk.start_s <= line["start_s"] < chunk.end_s:
                out.append(Segment(f"{session_id}-L{line['line']}", session_id, line["text"],
                                   float(line["start_s"]), float(line["end_s"]), line["speaker"]))
        return out
