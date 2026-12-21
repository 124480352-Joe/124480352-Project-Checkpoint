"""Tests for live microphone input (D3). No microphone is needed: a fake
sound library plays a prepared signal into the same callback the real one uses."""
import sys
import threading
import time
import types
from dataclasses import replace

import pytest

from checkpoint.app import build_services, create_app
from checkpoint.audio_ingest import (AudioDeviceError, MicrophoneAudioSource, RecordedAudioSource,
                                     make_placeholder_recording)
from checkpoint.settings import load_settings

RATE = 16000


def install_fake_sounddevice(monkeypatch, seconds_of_sound=5.0, open_error=None, feed_forever=False,
                             loudness=4000):
    """Replace the sounddevice library with one that 'hears' a steady tone."""
    seen = {"closed": False, "started": False}

    class RawInputStream:
        def __init__(self, samplerate, channels, dtype, blocksize, device, callback):
            if open_error:
                raise open_error
            seen.update(samplerate=samplerate, channels=channels, dtype=dtype, device=device)
            self._callback, self._block = callback, blocksize
            self._running = False

        def start(self):
            seen["started"] = True
            self._running = True
            threading.Thread(target=self._feed, daemon=True).start()

        def _feed(self):
            block = loudness.to_bytes(2, "little", signed=True) * self._block
            sent = 0
            while self._running and (feed_forever or sent < seconds_of_sound * RATE):
                self._callback(block, self._block, None, None)
                sent += self._block
                time.sleep(0.002)

        def stop(self):
            self._running = False

        def close(self):
            seen["closed"] = True

    module = types.ModuleType("sounddevice")
    module.RawInputStream = RawInputStream
    monkeypatch.setitem(sys.modules, "sounddevice", module)
    return seen


def test_live_sound_is_cut_into_timed_chunks_in_the_speech_format(monkeypatch):
    seen = install_fake_sounddevice(monkeypatch, seconds_of_sound=5.0)
    source = MicrophoneAudioSource(chunk_seconds=2.0)
    chunks = []
    for chunk in source.chunks():
        chunks.append(chunk)
        if len(chunks) == 2:
            source.stop()
    assert (seen["samplerate"], seen["channels"], seen["dtype"]) == (16000, 1, "int16")
    assert [c.index for c in chunks[:2]] == [0, 1] and [c.start_s for c in chunks[:2]] == [0.0, 2.0]
    assert all(len(c.data) == 2 * 2 * RATE for c in chunks[:2])        # 2 seconds of 16-bit audio
    assert [c.final for c in chunks] == [False] * (len(chunks) - 1) + [True]
    assert seen["closed"]                                              # the microphone is released


def test_stopping_gives_one_last_final_chunk_with_the_remaining_sound_and_silence(monkeypatch):
    install_fake_sounddevice(monkeypatch, feed_forever=True)
    source = MicrophoneAudioSource(chunk_seconds=30.0)             # too long to fill: only the stop ends it
    threading.Timer(0.6, source.stop).start()
    chunks = list(source.chunks())
    assert len(chunks) == 1 and chunks[0].final
    assert chunks[0].data[-2 * RATE:] == b"\x00\x00" * RATE          # the closing second of silence
    assert len(chunks[0].data) > 2 * RATE                            # and the speech heard before the stop


def test_the_level_and_time_heard_are_reported_for_the_live_page(monkeypatch):
    install_fake_sounddevice(monkeypatch, feed_forever=True, loudness=8000)
    source = MicrophoneAudioSource(chunk_seconds=30.0)
    threading.Timer(0.5, source.stop).start()
    list(source.chunks())
    assert source.level == 1.0 and source.heard_s > 0.5


def test_a_debate_stops_by_itself_after_the_time_limit(monkeypatch):
    install_fake_sounddevice(monkeypatch, feed_forever=True)
    source = MicrophoneAudioSource(chunk_seconds=30.0, max_seconds=0.5)
    assert list(source.chunks())[-1].final


def test_the_chosen_microphone_is_passed_on(monkeypatch):
    seen = install_fake_sounddevice(monkeypatch, feed_forever=True)

    def listen_briefly(device):
        source = MicrophoneAudioSource(0.1, device=device)
        threading.Timer(0.3, source.stop).start()           # a live source only ends when it is stopped
        list(source.chunks())
        return seen["device"]

    assert listen_briefly("3") == 3                          # a number is a device index
    assert listen_briefly("Headset (USB)") == "Headset (USB)"   # anything else is a name
    assert listen_briefly("") is None                        # blank = the default microphone


def test_a_missing_library_gives_a_plain_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)             # makes "import sounddevice" fail
    with pytest.raises(AudioDeviceError) as err:
        list(MicrophoneAudioSource().chunks())
    assert "pip install sounddevice" in str(err.value)


def test_no_microphone_gives_a_plain_message(monkeypatch):
    install_fake_sounddevice(monkeypatch, open_error=OSError("no input device"))
    with pytest.raises(AudioDeviceError) as err:
        list(MicrophoneAudioSource().chunks())
    assert "microphone" in str(err.value) and "list_microphones" in str(err.value)


# ------------------------------------------------------------------ in the whole app
class EchoTranscriber:
    """Stands in for Whisper: says how many seconds of audio each chunk held."""
    def transcribe(self, chunk, key_terms, session_id):
        from checkpoint.contracts import Segment
        return [Segment(f"m{chunk.index}", session_id, f"Rents have doubled since 2020. ({len(chunk.data)})",
                        chunk.start_s, chunk.end_s, "")]


def live_services(make_services, monkeypatch, **changes):
    base = make_services().settings
    settings = replace(base, audio_source="mic", chunk_seconds=1.0, **changes)
    return build_services(settings, transcriber=EchoTranscriber())


def test_speech_from_the_microphone_becomes_cards_and_stop_ends_the_debate(make_services, monkeypatch):
    install_fake_sounddevice(monkeypatch, feed_forever=True)
    services = live_services(make_services, monkeypatch)
    session = services.setup.create_session("Live", ["housing"], ["rent"], ["city_stats", "factchecks"])
    services.runner.start(session.session_id)
    for _ in range(100):
        if services.review.list_cards(session.session_id):
            break
        time.sleep(0.05)
    status = services.runner.live_status(session.session_id)
    assert status is not None and status["heard_s"] > 0
    assert not services.runner.is_finished(session.session_id)
    services.runner.stop(session.session_id)
    for _ in range(100):
        if services.runner.is_finished(session.session_id):
            break
        time.sleep(0.05)
    assert services.runner.is_finished(session.session_id)
    cards = services.review.list_cards(session.session_id)
    assert cards and cards[0]["claim_text"].startswith("Rents have doubled since 2020")
    assert cards[0]["verdict"] == "Contradicted"


def test_with_no_microphone_the_debate_ends_with_a_banner_not_a_crash(make_services, monkeypatch):
    install_fake_sounddevice(monkeypatch, open_error=OSError("no input device"))
    services = live_services(make_services, monkeypatch)
    session = services.setup.create_session("Live", ["housing"], ["rent"], ["city_stats"])
    services.runner.start(session.session_id, wait=True)
    assert services.runner.is_finished(session.session_id)
    assert "microphone" in services.review.get_banner(session.session_id)


def test_the_microphone_refuses_to_start_without_real_speech_recognition(make_services):
    settings = replace(make_services().settings, audio_source="mic", transcriber_mode="scripted")
    with pytest.raises(ValueError) as err:
        build_services(settings)
    assert "CHECKPOINT_TRANSCRIBER=whisper" in str(err.value)


def test_the_stop_button_works_through_the_web_interface(make_services, monkeypatch):
    install_fake_sounddevice(monkeypatch, feed_forever=True)
    services = live_services(make_services, monkeypatch)
    client = create_app(services).test_client()
    session = services.setup.create_session("Live", ["housing"], ["rent"], ["city_stats"])
    services.runner.start(session.session_id)
    time.sleep(0.3)
    data = client.get(f"/api/sessions/{session.session_id}/cards").get_json()
    assert data["mic"]["heard_s"] > 0 and data["usage"]["input"] == "microphone"
    assert client.post(f"/api/sessions/{session.session_id}/stop").status_code == 202
    assert client.post("/api/sessions/nope/stop").status_code == 404
    for _ in range(100):
        if services.runner.is_finished(session.session_id):
            break
        time.sleep(0.05)
    assert services.runner.is_finished(session.session_id)


# ------------------------------------------------------------------ stopping a recording, and settings
def test_a_recording_can_be_stopped_early(tmp_path):
    path = make_placeholder_recording(tmp_path / "a.wav", 10)
    source = RecordedAudioSource(path, chunk_seconds=1, speed=0)
    got = []
    for chunk in source.chunks():
        got.append(chunk)
        if len(got) == 3:
            source.stop()
    assert len(got) == 3


def test_recorded_debates_report_no_microphone(services):
    session = services.setup.create_session("T", ["a"], ["rent"], ["city_stats"])
    services.runner.start(session.session_id, wait=True)
    assert services.runner.live_status(session.session_id) is None


def test_the_microphone_is_chosen_in_the_settings(monkeypatch):
    for name in ("CHECKPOINT_MODE", "CHECKPOINT_TRANSCRIBER", "CHECKPOINT_LLM", "CHECKPOINT_CHUNK_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CHECKPOINT_AUDIO", "mic")
    monkeypatch.setenv("CHECKPOINT_MIC_DEVICE", "2")
    monkeypatch.setenv("CHECKPOINT_MAX_MINUTES", "5")
    settings = load_settings()
    assert (settings.audio_source, settings.mic_device, settings.max_live_minutes) == ("mic", "2", 5.0)
    assert settings.chunk_seconds == 6.0                  # shorter pieces keep the delay down when live
    monkeypatch.setenv("CHECKPOINT_AUDIO", "data/example/example_debate.wav")
    assert load_settings().audio_source == "file"
