import time
from pathlib import Path

import pytest

from checkpoint.app import create_app


@pytest.fixture
def client(services):
    app = create_app(services)
    app.testing = True
    return app.test_client()


def make_session(client, **changes):
    body = {"title": "Debate", "topics": ["housing"], "key_terms": ["rent"],
            "source_ids": ["city_stats", "council_docs", "factchecks"]}
    body.update(changes)
    return client.post("/api/sessions", json=body)


def wait_until_finished(client, session_id):
    for _ in range(100):
        data = client.get(f"/api/sessions/{session_id}/cards").get_json()
        if data["finished"]:
            return data
        time.sleep(0.05)
    raise AssertionError("the debate did not finish")


def test_the_pages_load(client):
    assert client.get("/").status_code == 200
    session_id = make_session(client).get_json()["session_id"]
    assert client.get(f"/live/{session_id}").status_code == 200
    assert client.get("/live/nope").status_code == 404
    assert client.get("/card/nope").status_code == 404


def test_the_source_list_is_served(client):
    data = client.get("/api/sources").get_json()
    assert [s["source_id"] for s in data] == ["city_stats", "council_docs", "factchecks"]


def test_a_bad_setup_form_gets_a_plain_error(client):
    reply = make_session(client, source_ids=["made_up"])
    assert reply.status_code == 400 and "Unknown source" in reply.get_json()["error"]
    assert make_session(client, title="").status_code == 400


def test_the_debate_can_be_started_and_cards_appear(client):
    session_id = make_session(client).get_json()["session_id"]
    assert client.post(f"/api/sessions/{session_id}/start").status_code == 202
    data = wait_until_finished(client, session_id)
    assert len(data["cards"]) == 9 and len(data["transcript"]) == 14


def test_starting_an_unknown_debate_is_a_404(client):
    assert client.post("/api/sessions/nope/start").status_code == 404


def test_approving_before_opening_the_evidence_is_refused(client):
    session_id = make_session(client).get_json()["session_id"]
    client.post(f"/api/sessions/{session_id}/start")
    card_id = wait_until_finished(client, session_id)["cards"][0]["card_id"]
    refused = client.post(f"/api/cards/{card_id}/decision", json={"decision": "approve"})
    assert refused.status_code == 409
    assert client.post(f"/api/cards/{card_id}/opened").status_code == 200
    assert client.post(f"/api/cards/{card_id}/decision", json={"decision": "approve"}).status_code == 200
    assert client.post(f"/api/cards/{card_id}/decision", json={"decision": "reject"}).status_code == 409


def test_a_bad_decision_is_a_400_and_an_unknown_card_a_404(client):
    session_id = make_session(client).get_json()["session_id"]
    client.post(f"/api/sessions/{session_id}/start")
    card_id = wait_until_finished(client, session_id)["cards"][0]["card_id"]
    assert client.post(f"/api/cards/{card_id}/decision", json={"decision": "publish"}).status_code == 400
    assert client.post("/api/cards/nope/decision", json={"decision": "reject"}).status_code == 404
    assert client.get("/api/cards/nope").status_code == 404


def test_a_card_shows_the_sources_that_were_checked(client):
    session_id = make_session(client, source_ids=["factchecks"]).get_json()["session_id"]
    client.post(f"/api/sessions/{session_id}/start")
    data = wait_until_finished(client, session_id)
    card = client.get("/api/cards/" + data["cards"][0]["card_id"]).get_json()
    assert card["selected"] == ["factchecks"] and card["source_names"]["factchecks"] == "Published fact-checks"


def test_the_pages_escape_quotes_and_only_link_to_web_addresses():
    """Text from outside sources is shown on the page, so it must not be able to break out of it.
    (The pages are plain files, so this checks that the protective helpers are in them.)"""
    root = Path(__file__).resolve().parent.parent / "checkpoint" / "review_ui" / "templates"
    card = (root / "card.html").read_text(encoding="utf-8")
    live = (root / "live.html").read_text(encoding="utf-8")
    assert "&quot;" in card and "&quot;" in live
    assert "safeUrl" in card and "https?" in card
