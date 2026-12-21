"""Make a spoken version of the example debate, so speech recognition can be tried.

    pip install pyttsx3 numpy
    python -m tools.make_example_audio                  # data/example/example_debate.wav
    python -m tools.make_example_audio --noise-db 15    # the same, with background noise added

Each candidate gets a different computer voice (on Windows these are the
built-in voices, for example David and Zira). The result is a 16 kHz mono WAV,
the format the app needs. It is synthetic speech, so it is an easier test than
real people talking: say so when you report the results.

To use your own recording instead, make sure it is 16 kHz mono 16-bit WAV:
    ffmpeg -i input.mp3 -ar 16000 -ac 1 -sample_fmt s16 output.wav"""
import argparse
import json
import sys
import tempfile
import wave
from pathlib import Path

from checkpoint.settings import ROOT

RATE = 16000


def read_wav_16k(path: Path):
    """Read any 16-bit WAV and return mono 16 kHz samples (numpy int16)."""
    import numpy as np
    with wave.open(str(path), "rb") as wav:
        rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
        if width != 2:
            raise ValueError(f"{path.name}: expected 16-bit audio, got {width * 8}-bit")
        data = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16).astype("float32")
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    if rate != RATE and len(data):
        target = int(len(data) * RATE / rate)
        data = np.interp(np.linspace(0, len(data) - 1, target), np.arange(len(data)), data)
    return data.astype("int16")


def assemble(clips, noise_db=None, tail_s: float = 2.0, seed: int = 1):
    """Place clips on a timeline. clips = [(start_s, samples)]. A clip that runs
    past the start of the next one pushes the next one later. Returns (samples, placed starts)."""
    import numpy as np
    cursor, placed = 0.0, []
    for start_s, samples in clips:
        start = max(start_s, cursor)
        placed.append(start)
        cursor = start + len(samples) / RATE + 0.3          # a short pause between speakers
    total = np.zeros(int((cursor + tail_s) * RATE), dtype="float32")
    for start, (_, samples) in zip(placed, clips):
        begin = int(start * RATE)
        total[begin:begin + len(samples)] += samples
    if noise_db is not None:
        rng = np.random.default_rng(seed)                   # fixed seed: the same noise every time
        power = float(np.mean(total[total != 0] ** 2)) if np.any(total) else 1.0
        total += rng.normal(0, (power / (10 ** (noise_db / 10))) ** 0.5, len(total))
    return np.clip(total, -32768, 32767).astype("int16"), placed


def write_wav(path: Path, samples) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(samples.tobytes())


def speak_lines(lines, speaker_rate: int = 175):
    """Use the computer's own voices to say every line. Returns [(start_s, samples)]."""
    import pyttsx3
    engine = pyttsx3.init()
    voices = engine.getProperty("voices")
    speakers = sorted({l["speaker"] for l in lines})
    engine.setProperty("rate", speaker_rate)
    clips = []
    with tempfile.TemporaryDirectory() as folder:
        for number, line in enumerate(lines):
            engine.setProperty("voice", voices[speakers.index(line["speaker"]) % len(voices)].id)
            path = Path(folder) / f"line{number}.wav"
            engine.save_to_file(line["text"], str(path))
            engine.runAndWait()
            clips.append((line["start_s"], read_wav_16k(path)))
    return clips


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--script", type=Path, default=ROOT / "data" / "example" / "debate_script.json")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "example" / "example_debate.wav")
    parser.add_argument("--noise-db", type=float, default=None,
                        help="add background noise at this signal-to-noise ratio (15 is clearly noisy)")
    args = parser.parse_args(argv)
    lines = json.loads(args.script.read_text(encoding="utf-8"))["lines"]
    try:
        clips = speak_lines(lines)
    except ImportError:
        print("This needs the voice library. Run:  pip install pyttsx3 numpy")
        return 1
    samples, placed = assemble(clips, args.noise_db)
    late = [l["line"] for l, p in zip(lines, placed) if p > l["start_s"] + 0.01]
    write_wav(args.out, samples)
    print(f"Saved {len(samples) / RATE:.0f} seconds of audio to {args.out}")
    if late:
        print(f"Note: lines {late} ran long and were moved later than the script's timings.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
