import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from checkpoint.app import build_services
from checkpoint.settings import DATA_DIR, load_settings

ALL_SOURCES = ["city_stats", "council_docs", "factchecks"]
KEY_TERMS = ["waiting list", "bus fare", "rent", "homes", "cycle lanes", "transport budget", "unemployment"]


@pytest.fixture(autouse=True)
def settings_come_only_from_the_test(monkeypatch):
    """Tests must give the same result on every computer, so a personal .env file and any
    CHECKPOINT_ or LLM_ settings in the environment are ignored while they run."""
    monkeypatch.setattr("checkpoint.settings._load_env_file", lambda: None)
    for name in list(os.environ):
        if name.startswith(("CHECKPOINT_", "LLM_")) or name == "WHISPER_MODEL":
            monkeypatch.delenv(name)


@pytest.fixture
def data_dir() -> Path:
    return DATA_DIR


@pytest.fixture
def make_services(tmp_path):
    """Build the whole application with no waiting between audio chunks."""
    def build(**overrides):
        settings = replace(load_settings(), mode="doubles", transcriber_mode="scripted", llm_mode="standin",
                           outages=(), replay_speed=0, chunk_seconds=2.0,
                           audio_path=tmp_path / "debate.wav")
        return build_services(settings, **overrides)
    return build


@pytest.fixture
def services(make_services):
    return make_services()


def run_debate(services, source_ids=None):
    """Create a session, play the whole example debate and return (session, cards by line)."""
    session = services.setup.create_session("Debate between Candidate A and Candidate B",
                                            ["Topic 1", "Topic 2", "Topic 3"], KEY_TERMS,
                                            source_ids or ALL_SOURCES)
    services.runner.start(session.session_id, wait=True)
    cards = {}
    for card in services.review.list_cards(session.session_id):
        line = int(card["card_id"].split("-L")[1].split("-")[0])
        cards[line] = card
    return session, cards


@pytest.fixture
def script(data_dir):
    lines = json.loads((data_dir / "debate_script.json").read_text(encoding="utf-8"))["lines"]
    return {line["line"]: line for line in lines}