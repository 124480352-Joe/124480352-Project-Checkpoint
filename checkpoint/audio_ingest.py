"""Audio Ingest: takes in the debate audio and cuts it into short chunks.

The target design takes a live stream. The prototype plays a recorded WAV file
instead, at real-time speed, which avoids broadcast rights and network set-up
while keeping the same AudioSource interface.
"""
import queue
import threading
import time
import wave
from array import array
from pathlib import Path
from typing import Iterator, Optional

from checkpoint.contracts import AudioChunk

SAMPLE_RATE = 16000


class AudioFormatError(ValueError):
    """The recording is not 16 kHz, mono, 16-bit WAV, which the speech model needs."""


class AudioDeviceError(RuntimeError):
    """The microphone could not be used. The message says what to do about it."""


class RecordedAudioSource:
    def __init__(self, wav_path: Path, chunk_seconds: float = 2.0, speed: float = 1.0) -> None:
        self._path = Path(wav_path)
        self._chunk_seconds = chunk_seconds
        self._speed = speed      # 1.0 = real time, 0 = no waiting between chunks
        self._stopped = threading.Event()

    def stop(self) -> None:
        """End playback after the chunk that is being played."""
        self._stopped.set()

    def chunks(self) -> Iterator[AudioChunk]:
        with wave.open(str(self._path), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                raise AudioFormatError(
                    f"{self._path.name} is {wav.getframerate()} Hz, {wav.getnchannels()} channel(s), "
                    f"{wav.getsampwidth() * 8}-bit. It must be 16000 Hz, 1 channel, 16-bit. "
                    "Convert it with: ffmpeg -i input.wav -ar 16000 -ac 1 -sample_fmt s16 output.wav")
            rate = wav.getframerate()
            frames_per_chunk = int(rate * self._chunk_seconds)
            index = 0
            data = wav.readframes(frames_per_chunk)
            while data and not self._stopped.is_set():
                following = wav.readframes(frames_per_chunk)      # read ahead, so the last chunk can say so
                frames = len(data) // (wav.getsampwidth() * wav.getnchannels())
                start = index * self._chunk_seconds
                yield AudioChunk(index, start, start + frames / rate, data, final=not following)
                if self._speed > 0:
                    time.sleep(self._chunk_seconds / self._speed)
                index += 1
                data = following


class MicrophoneAudioSource:
    """Live audio from the computer's microphone (or headset), in short chunks.

    Needs `pip install sounddevice`. Sound is captured at 16 kHz mono, the
    format the speech model needs, and handed on every chunk_seconds. Call
    stop() to end: the last chunk is then marked final, with a moment of
    silence added, so the speech model finishes any sentence it was holding."""

    def __init__(self, chunk_seconds: float = 6.0, device: Optional[str] = None,
                 max_seconds: float = 1800.0) -> None:
        self._chunk_seconds = chunk_seconds
        self._device = _device_arg(device)
        self._max_seconds = max_seconds
        self._stopped = threading.Event()
        self.level = 0.0          # loudness of the latest sound, 0 to 1, shown on the live page
        self.heard_s = 0.0        # seconds of audio captured so far

    def stop(self) -> None:
        self._stopped.set()

    def chunks(self) -> Iterator[AudioChunk]:
        try:
            import sounddevice
        except ImportError as err:
            raise AudioDeviceError("The microphone needs the sounddevice library. "
                                   "Run: pip install sounddevice") from err
        blocks: queue.Queue = queue.Queue()

        def on_sound(indata, frames, time_info, status) -> None:      # runs on the audio thread
            data = bytes(indata)
            samples = array("h")
            samples.frombytes(data)
            if samples:
                self.level = min(1.0, (sum(s * s for s in samples) / len(samples)) ** 0.5 / 8000)
            blocks.put(data)

        try:
            stream = sounddevice.RawInputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                                                blocksize=SAMPLE_RATE // 10, device=self._device,
                                                callback=on_sound)
            stream.start()
        except Exception as err:
            raise AudioDeviceError(
                f"Could not open the microphone ({err}). Check that a microphone or headset is plugged in, "
                "that the computer lets this program use it, and which one is chosen "
                "(python -m tools.list_microphones).") from err
        per_chunk = int(SAMPLE_RATE * self._chunk_seconds) * 2           # bytes of 16-bit audio
        pending, index, sent = bytearray(), 0, 0
        try:
            while not self._stopped.is_set() and self.heard_s < self._max_seconds:
                try:
                    block = blocks.get(timeout=0.2)
                except queue.Empty:
                    continue
                pending += block
                self.heard_s += len(block) / 2 / SAMPLE_RATE
                while len(pending) >= per_chunk:
                    data = bytes(pending[:per_chunk])
                    del pending[:per_chunk]
                    yield AudioChunk(index, sent / 2 / SAMPLE_RATE, (sent + len(data)) / 2 / SAMPLE_RATE, data)
                    index, sent = index + 1, sent + len(data)
            while not blocks.empty():                                    # sound captured while stopping
                pending += blocks.get_nowait()
            data = bytes(pending) + b"\x00\x00" * SAMPLE_RATE             # plus one second of silence
            yield AudioChunk(index, sent / 2 / SAMPLE_RATE, (sent + len(data)) / 2 / SAMPLE_RATE, data, final=True)
        finally:
            stream.stop()
            stream.close()


def _device_arg(device):
    """A device chosen in .env is text: a number means the device's index, anything else its name."""
    if device is None or str(device).strip() == "":
        return None
    return int(device) if str(device).strip().isdigit() else str(device).strip()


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
