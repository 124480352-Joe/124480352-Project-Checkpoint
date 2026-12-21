"""Measure how well speech recognition hears a recording.

    python -m tools.transcribe_check                       # data/example/example_debate.wav
    python -m tools.transcribe_check --audio my_clip.wav

It plays the recording through the same Whisper code the app uses, compares the
text with the script, and reports the word error rate (lower is better), how
many of the figures were heard correctly, and each sentence side by side.
Needs: pip install faster-whisper   (the model downloads the first time)."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from checkpoint.audio_ingest import RecordedAudioSource
from checkpoint.settings import ROOT, load_settings
from tools.metrics import number_recall, word_error_rate

DEFAULT_AUDIO = ROOT / "data" / "example" / "example_debate.wav"
DEFAULT_SCRIPT = ROOT / "data" / "example" / "debate_script.json"


def transcribe_file(audio_path: Path, transcriber, key_terms, chunk_seconds: float):
    segments = []
    for chunk in RecordedAudioSource(audio_path, chunk_seconds, speed=0).chunks():
        segments.extend(transcriber.transcribe(chunk, key_terms, "check"))
    return segments


def compare(script_lines: list[dict], segments) -> dict:
    """Match each heard piece to the script line it overlaps most, then score."""
    heard = {line["line"]: [] for line in script_lines}
    for seg in segments:
        mid = (seg.start_s + seg.end_s) / 2
        best = min(script_lines, key=lambda l: 0 if l["start_s"] <= mid < l["end_s"]
                   else min(abs(mid - l["start_s"]), abs(mid - l["end_s"])))
        heard[best["line"]].append(seg.text)
    rows = []
    for line in script_lines:
        hypothesis = " ".join(heard[line["line"]])
        rows.append({"line": line["line"], "reference": line["text"], "heard": hypothesis,
                     "wer": word_error_rate(line["text"], hypothesis)})
    reference = " ".join(l["text"] for l in script_lines)
    hypothesis = " ".join(r["heard"] for r in rows)
    found, wanted = number_recall(reference, hypothesis)
    return {"wer": word_error_rate(reference, hypothesis), "numbers_found": found,
            "numbers_total": wanted, "rows": rows}


def report(result: dict, model: str, audio: Path) -> str:
    lines = [f"# Speech recognition check ({datetime.now():%Y-%m-%d %H:%M})", "",
             f"- Model: Whisper **{model}** (runs on this computer)", f"- Recording: {audio.name}",
             f"- Word error rate: **{result['wer'] * 100:.1f}%** (lower is better)",
             f"- Figures heard correctly: {result['numbers_found']} of {result['numbers_total']}", "",
             "| Line | Script said | Heard | Word error |", "|---|---|---|---|"]
    for r in result["rows"]:
        lines.append(f"| {r['line']} | {r['reference']} | {r['heard'] or '(nothing)'} | {r['wer'] * 100:.0f}% |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--script", type=Path, default=DEFAULT_SCRIPT)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    if not args.audio.exists():
        print(f"No recording at {args.audio}. Make one with: python -m tools.make_example_audio")
        return 1
    from checkpoint.transcriber import WhisperTranscriber      # imported here: needs faster-whisper
    settings = load_settings()
    brief = json.loads((settings.data_dir / "brief.json").read_text(encoding="utf-8"))
    script = json.loads(args.script.read_text(encoding="utf-8"))["lines"]
    print(f"Loading Whisper '{settings.whisper_model}' (the first run downloads it)...")
    transcriber = WhisperTranscriber(settings.whisper_model)
    segments = transcribe_file(args.audio, transcriber, brief["key_terms"], settings.chunk_seconds)
    text = report(compare(script, segments), settings.whisper_model, args.audio)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"transcription_{args.audio.stem}_{datetime.now():%Y%m%d_%H%M%S}.md"
    path.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
