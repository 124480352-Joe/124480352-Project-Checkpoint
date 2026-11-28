"""Audio Ingest: takes in the debate audio and cuts it into short chunks.

The target design takes a live stream. The prototype plays a recorded WAV file
instead, at real-time speed, which avoids broadcast rights and network set-up
while keeping the same AudioSource interface.
"""
import time
import wave
from pathlib import Path
from typing import Iterator

from checkpoint.contracts import AudioChunk

SAMPLE_RATE = 16000


class RecordedAudioSource:
    def __init__(self, wav_path: Path, chunk_seconds: float = 2.0, speed: float = 1.0) -> None:
        self._path = Path(wav_path)
        self._chunk_seconds = chunk_seconds
        self._speed = speed      # 1.0 = real time, 0 = no waiting between chunks

    def chunks(self) -> Iterator[AudioChunk]:
        with wave.open(str(self._path), "rb") as wav:
            rate = wav.getframerate()
            frames_per_chunk = int(rate * self._chunk_seconds)
            index = 0
            while True:
                data = wav.readframes(frames_per_chunk)
                if not data:
                    break
                frames = len(data) // (wav.getsampwidth() * wav.getnchannels())
                start = index * self._chunk_seconds
                yield AudioChunk(index, start, start + frames / rate, data)
                if self._speed > 0:
                    time.sleep(self._chunk_seconds / self._speed)
                index += 1


def make_placeholder_recording(path: Path, seconds: float) -> Path:
    """Write a silent WAV file. The prototype has no real debate recording yet,
    so this stands in for one: the transcript comes from the scripted
    transcriber, not from the audio."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(b"\x00\x00" * int(SAMPLE_RATE * seconds))
    return path
