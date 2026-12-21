"""Tests for the parts that talk to real models (D3).

No real model is needed: the language model client is tested against a tiny
web server that runs inside the test, and the speech model is replaced by a
fake that has the same shape as the real library."""
import json
import sys
import threading
import types
import wave
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from checkpoint.audio_ingest import AudioFormatError, RecordedAudioSource
from checkpoint.contracts import AudioChunk
from checkpoint.llm_client import (HttpLlmClient, LlmUnavailable, LocalLlmClient,
                                   parse_model_json)
from checkpoint.settings import load_settings


# ------------------------------------------------------------------ a tiny fake model server
class FakeModelServer:
    """Answers like Ollama (/api/chat) or like a chat-completions service."""

    def __init__(self, replies, responder=None):
        self.replies = list(replies)        # each is (status, body-dict) or "hang"
        self.responder = responder          # or a function that works out each reply from the request
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                outer.requests.append({"path": self.path, "headers": dict(self.headers),
                                       "body": json.loads(self.rfile.read(length))})
                if outer.responder:
                    reply = outer.responder(outer.requests[-1]["body"])
                else:
                    reply = outer.replies.pop(0) if outer.replies else (500, {})
                if reply == "hang":
                    threading.Event().wait(1.0)
                    reply = (200, {})
                status, body = reply
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def server():
    made = []

    def make(replies=(), responder=None):
        made.append(FakeModelServer(replies, responder))
        return made[-1]
    yield make
    for s in made:
        s.close()


def ollama_reply(content):
    return 200, {"message": {"role": "assistant", "content": content}}


# ------------------------------------------------------------------ reading the model's JSON
def test_json_is_found_inside_a_code_fence_or_extra_words():
    assert parse_model_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_model_json('Sure! Here it is: {"a": {"b": 2}} Hope that helps.') == {"a": {"b": 2}}


@pytest.mark.parametrize("bad", ["", "no json here", "[1, 2]", "{broken", None, 5])
def test_text_without_a_json_object_is_refused(bad):
    with pytest.raises(ValueError):
        parse_model_json(bad)


# ------------------------------------------------------------------ the local model client
def test_the_local_client_needs_no_key_and_asks_for_json(server):
    s = server([ollama_reply('{"verdict": "Supported"}')])
    client = LocalLlmClient("llama3.2:3b", s.url, timeout_s=5, retries=0)
    assert client.complete_json("system text", "user text") == {"verdict": "Supported"}
    sent = s.requests[0]
    assert sent["path"] == "/api/chat"
    assert "Authorization" not in sent["headers"]
    assert sent["body"]["format"] == "json" and sent["body"]["stream"] is False
    assert sent["body"]["options"]["temperature"] == 0
    assert [m["role"] for m in sent["body"]["messages"]] == ["system", "user"]


def test_the_local_client_tries_again_after_an_error(server):
    s = server([(500, {}), ollama_reply('{"ok": true}')])
    assert LocalLlmClient("m", s.url, 5, retries=1).complete_json("s", "u") == {"ok": True}
    assert len(s.requests) == 2


def test_the_local_client_gives_up_cleanly_when_the_reply_is_not_json(server):
    s = server([ollama_reply("I cannot do that."), ollama_reply("Still no.")])
    with pytest.raises(LlmUnavailable):
        LocalLlmClient("m", s.url, 5, retries=1).complete_json("s", "u")


def test_the_local_client_gives_up_cleanly_on_a_timeout(server):
    s = server(["hang"])
    with pytest.raises(LlmUnavailable):
        LocalLlmClient("m", s.url, timeout_s=0.2, retries=0).complete_json("s", "u")


def test_the_local_client_gives_up_cleanly_when_nothing_is_running():
    with pytest.raises(LlmUnavailable):
        LocalLlmClient("m", "http://127.0.0.1:1", timeout_s=0.5, retries=0).complete_json("s", "u")


def test_the_local_client_needs_a_model_name():
    with pytest.raises(LlmUnavailable):
        LocalLlmClient("model-name-here")


# ------------------------------------------------------------------ the online client
def test_the_online_client_sends_the_key_and_reads_the_answer(server):
    s = server([(200, {"choices": [{"message": {"content": '{"x": 1}'}}]})])
    client = HttpLlmClient(s.url, "test-key", "m", timeout_s=5, retries=0)
    assert client.complete_json("s", "u") == {"x": 1}
    assert s.requests[0]["path"] == "/chat/completions"
    assert s.requests[0]["headers"]["Authorization"] == "Bearer test-key"


def test_the_online_client_survives_an_odd_reply(server):
    s = server([(200, {"choices": []})])
    with pytest.raises(LlmUnavailable):
        HttpLlmClient(s.url, "k", "m", timeout_s=5, retries=0).complete_json("s", "u")


# ------------------------------------------------------------------ the speech model (faked)
@pytest.fixture
def fake_whisper(monkeypatch):
    pytest.importorskip("numpy")
    seen = {}

    class Piece:
        def __init__(self, text, start, end, no_speech_prob=0.0):
            self.text, self.start, self.end, self.no_speech_prob = text, start, end, no_speech_prob

    class WhisperModel:
        def __init__(self, size, **kwargs):
            seen["size"], seen["init"] = size, kwargs

        def transcribe(self, audio, **kwargs):
            seen["audio"], seen["kwargs"] = audio, kwargs
            return iter([Piece("  Rents have doubled.  ", 0.5, 2.0), Piece("Thank you.", 2.0, 3.0, 0.9),
                         Piece("   ", 3.0, 4.0)]), None

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return seen


def test_the_speech_model_gets_the_audio_and_key_terms_and_returns_timed_text(fake_whisper):
    from checkpoint.transcriber import WhisperTranscriber
    chunk = AudioChunk(2, 20.0, 22.0, (b"\x00\x40") * 16000, final=True)           # 1 second of audio
    segments = WhisperTranscriber("base").transcribe(chunk, ["rent", "bus fare"], "s1")
    assert fake_whisper["size"] == "base"
    assert fake_whisper["kwargs"]["initial_prompt"] == "rent, bus fare"
    assert fake_whisper["kwargs"]["vad_filter"] is True          # silence is skipped, so no invented words
    assert len(fake_whisper["audio"]) == 16000 and fake_whisper["audio"].dtype.name == "float32"
    assert [(s.text, s.start_s, s.end_s) for s in segments] == [("Rents have doubled.", 20.5, 22.0)]
    assert segments[0].session_id == "s1"


def test_pieces_that_are_probably_not_speech_are_dropped(fake_whisper):
    from checkpoint.transcriber import WhisperTranscriber
    segments = WhisperTranscriber().transcribe(AudioChunk(0, 0, 1, b"\x00\x00" * 100, final=True), [], "s1")
    assert "Thank you." not in [s.text for s in segments]


def test_a_sentence_cut_by_the_end_of_a_chunk_is_finished_in_the_next_one(monkeypatch):
    pytest.importorskip("numpy")

    class Piece:
        def __init__(self, text, start, end):
            self.text, self.start, self.end, self.no_speech_prob = text, start, end, 0.0

    calls = []

    class WhisperModel:
        def __init__(self, *a, **k):
            pass

        def transcribe(self, audio, **kwargs):
            calls.append(len(audio) / 16000)
            if len(calls) == 1:         # 10 s of audio: one full sentence, one cut off at the end
                return iter([Piece("We cut the waiting list.", 1.0, 4.0), Piece("Rents have", 8.0, 10.0)]), None
            return iter([Piece("Rents have doubled since 2020.", 0.0, 3.0)]), None   # 2 s held + 10 s new

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    from checkpoint.transcriber import WhisperTranscriber
    t = WhisperTranscriber()
    second = 16000 * b"\x00\x00"
    first = t.transcribe(AudioChunk(0, 0, 10, 10 * second), [], "s1")
    assert [s.text for s in first] == ["We cut the waiting list."]
    rest = t.transcribe(AudioChunk(1, 10, 20, 10 * second, final=True), [], "s1")
    assert calls == [10.0, 12.0]                          # the held 2 seconds were put back in front
    assert [(s.text, s.start_s) for s in rest] == [("Rents have doubled since 2020.", 8.0)]


# ------------------------------------------------------------------ recordings
def write_wav(path, rate=16000, channels=1, seconds=1):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * rate * channels * seconds)
    return path


@pytest.mark.parametrize("rate,channels", [(44100, 1), (16000, 2)])
def test_a_recording_in_the_wrong_format_is_refused_with_a_clear_message(tmp_path, rate, channels):
    path = write_wav(tmp_path / "bad.wav", rate, channels)
    with pytest.raises(AudioFormatError) as err:
        list(RecordedAudioSource(path, 2, 0).chunks())
    assert "16000 Hz" in str(err.value) and "ffmpeg" in str(err.value)


def test_only_the_last_chunk_of_a_recording_is_marked_final(tmp_path):
    path = write_wav(tmp_path / "a.wav", seconds=5)
    chunks = list(RecordedAudioSource(path, 2, 0).chunks())
    assert [c.final for c in chunks] == [False, False, True]


def test_a_missing_recording_in_speech_mode_gives_a_banner_not_a_crash(make_services, tmp_path):
    from checkpoint.app import build_services
    settings = replace(make_services().settings, transcriber_mode="whisper",
                       audio_path=tmp_path / "missing.wav")
    built = build_services(settings, transcriber=object())      # the real model is not needed for this check
    session = built.setup.create_session("T", ["a"], ["rent"], ["city_stats"])
    built.runner.start(session.session_id, wait=True)
    assert built.runner.is_finished(session.session_id)
    assert "missing.wav" in built.review.get_banner(session.session_id)


def test_an_unreadable_recording_gives_a_banner_not_a_crash(make_services, tmp_path):
    from checkpoint.app import build_services
    path = write_wav(tmp_path / "stereo.wav", 44100, 1)
    settings = replace(make_services().settings, transcriber_mode="whisper", audio_path=path)
    built = build_services(settings, transcriber=object())
    session = built.setup.create_session("T", ["a"], ["rent"], ["city_stats"])
    built.runner.start(session.session_id, wait=True)
    assert "16000 Hz" in built.review.get_banner(session.session_id)


# ------------------------------------------------------------------ settings
def test_each_ai_part_has_its_own_switch(monkeypatch):
    for name in ("CHECKPOINT_MODE", "CHECKPOINT_TRANSCRIBER", "CHECKPOINT_LLM"):
        monkeypatch.delenv(name, raising=False)
    plain = load_settings()
    assert (plain.transcriber_mode, plain.llm_mode) == ("scripted", "standin")
    monkeypatch.setenv("CHECKPOINT_TRANSCRIBER", "whisper")
    monkeypatch.setenv("CHECKPOINT_LLM", "local")
    chosen = load_settings()
    assert (chosen.transcriber_mode, chosen.llm_mode) == ("whisper", "local")
    assert chosen.chunk_seconds == 10.0                       # longer pieces suit the speech model


def test_a_mistyped_setting_is_refused_instead_of_ignored(monkeypatch):
    monkeypatch.setenv("CHECKPOINT_LLM", "locall")
    with pytest.raises(ValueError):
        load_settings()


def test_the_example_env_file_can_be_copied_as_it_is(monkeypatch):
    """A student who copies .env.example to .env must get a working app, not a crash."""
    from pathlib import Path
    for line in (Path(__file__).resolve().parent.parent / ".env.example").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            key, value = line.split("=", 1)
            monkeypatch.setenv(key.strip(), value.strip())
    settings = load_settings()
    assert (settings.transcriber_mode, settings.llm_mode) == ("scripted", "standin")
    assert settings.audio_path.is_absolute() and settings.audio_path.name == "example_debate.wav"
    assert settings.outages == () and settings.demo_controls is False


def test_the_whole_app_runs_a_debate_through_the_local_model_client(make_services, server):
    """Everything real except the model itself: the app, the client, HTTP, the checks."""
    from checkpoint.app import build_services
    from tests.conftest import run_debate

    def model(body):
        user = body["messages"][1]["content"]
        if "<transcript>" in user:
            sentence = user.split("<transcript>\n")[1].split("\n</transcript>")[0]
            return ollama_reply(json.dumps({"claims": [{"text": sentence}] if "Rents" in sentence else []}))
        return ollama_reply('```json\n{"verdict": "Contradicted", "reason": "Rents rose by half.", '
                            '"cited_evidence_ids": ["ST-02"], "confidence": 0.9}\n```')

    s = server(responder=model)
    settings = replace(make_services().settings, llm_mode="local", llm_model="test-model",
                       llm_base_url=s.url, llm_timeout_s=5.0, llm_retries=0)
    services = build_services(settings)
    session, cards = run_debate(services)
    assert list(cards) == [4] and cards[4]["verdict"] == "Contradicted" and cards[4]["status"] == "checked"
    assert services.budget.used == 15            # 14 sentences, and one verdict for the one claim
    assert services.bus.errors == []
