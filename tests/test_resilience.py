"""D3 failure tests: what happens when a part is slow, wrong or switched off.

Each one checks the same promise: the debate keeps running, nothing crashes,
and the journalist is told plainly instead of being shown a wrong verdict."""
import time
from dataclasses import replace

import pytest

from checkpoint.app import create_app
from checkpoint.claim_detector import LlmClaimDetector
from checkpoint.contracts import NOT_ENOUGH, STATUS_UNAVAILABLE, SUPPORTED
from checkpoint.llm_client import BudgetedLlmClient, CallBudget, LlmUnavailable
from checkpoint.outage import OutageSwitch, SimulatedOutage, parse_outages
from checkpoint.retriever import ParallelRetriever
from checkpoint.verifier import LlmVerifier
from tests.conftest import run_debate
from tests.fakes import BrokenSource, FakeLlm, FixedSource, make_claim, make_evidence, make_info


# ------------------------------------------------------------------ retry for slow or failing sources
class SlowOnce(FixedSource):
    """Too slow the first time, quick the second time (a busy site)."""
    def __init__(self, info, items):
        super().__init__(info, items)
        self.calls = 0

    def search(self, claim):
        self.calls += 1
        if self.calls == 1:
            time.sleep(0.6)
        return list(self._items)


class FailsOnce(FixedSource):
    def __init__(self, info, items):
        super().__init__(info, items)
        self.calls = 0

    def search(self, claim):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("temporary error")
        return list(self._items)


def test_a_slow_source_is_tried_again_and_then_counts():
    src = SlowOnce(make_info("a", "a.example"), [make_evidence("E1", "a", "a.example")])
    result = ParallelRetriever(0.2, retries=1).retrieve(make_claim(), [src])
    assert result.answered == ("a",) and result.timed_out == () and len(result.evidence) == 1


def test_a_source_that_errors_once_is_tried_again():
    src = FailsOnce(make_info("a", "a.example"), [make_evidence("E1", "a", "a.example")])
    assert ParallelRetriever(1, retries=1).retrieve(make_claim(), [src]).answered == ("a",)


def test_a_source_that_keeps_failing_is_still_reported_after_the_retry():
    retriever = ParallelRetriever(1, retries=1)
    result = retriever.retrieve(make_claim(), [BrokenSource(make_info("bad", "b.example"))])
    assert result.failed == ("bad",) and retriever.requests == 2 and retriever.retried == 1


def test_working_sources_are_not_searched_twice():
    retriever = ParallelRetriever(1, retries=1)
    ok = FixedSource(make_info("ok", "o.example"), [make_evidence("E1", "ok", "o.example")])
    retriever.retrieve(make_claim(), [ok, BrokenSource(make_info("bad", "b.example"))])
    assert retriever.requests == 3          # ok once, bad twice


# ------------------------------------------------------------------ the outage switch
def test_the_switch_knows_which_parts_are_off():
    switch = OutageSwitch(["verifier"])
    switch.set("sources", True)
    assert switch.broken() == ["sources", "verifier"]
    switch.set("verifier", False)
    assert switch.broken() == ["sources"]
    with pytest.raises(ValueError):
        switch.set("toaster", True)


def test_outages_can_be_listed_in_one_setting():
    assert parse_outages(" verifier, sources ,") == ["verifier", "sources"]
    assert parse_outages("") == []


def with_outage(make_services, *parts, **changes):
    base = make_services()
    return make_services_with(base, outages=tuple(parts), **changes)


def make_services_with(base, **changes):
    from checkpoint.app import build_services
    return build_services(replace(base.settings, **changes))


def test_with_every_switch_off_nothing_changes(services, script):
    _, cards = run_debate(services)
    expected = {n: l["expected"] for n, l in script.items() if l["expected"] != "no claim"}
    assert {n: c["verdict"] for n, c in cards.items()} == expected


def test_checking_service_down(make_services, script):
    services = with_outage(make_services, "verifier")
    session, cards = run_debate(services)
    assert cards and all(c["status"] == STATUS_UNAVAILABLE and c["verdict"] == NOT_ENOUGH for c in cards.values())
    assert "unavailable" in services.review.get_banner(session.session_id)
    assert len(services.pipeline.transcript.lines(session.session_id)) == len(script)


def test_claim_detection_down(make_services, script):
    services = with_outage(make_services, "detector")
    session, cards = run_debate(services)
    assert cards == {} and "Claim detection" in services.review.get_banner(session.session_id)
    assert len(services.pipeline.transcript.lines(session.session_id)) == len(script)


def test_speech_recognition_down(make_services):
    services = with_outage(make_services, "transcriber")
    session, cards = run_debate(services)
    assert cards == {} and services.runner.is_finished(session.session_id)
    assert "Speech recognition" in services.review.get_banner(session.session_id)


def test_sources_stall(make_services):
    services = with_outage(make_services, "sources", source_timeout_s=0.15)
    session, cards = run_debate(services, ["city_stats", "factchecks"])
    assert cards and all(c["verdict"] == NOT_ENOUGH for c in cards.values())     # no evidence, so no verdict
    assert all("No evidence" in c["reason"] or "evidence" in c["reason"].lower() for c in cards.values())
    banner = services.review.get_banner(session.session_id)
    assert "city_stats" in banner and "factchecks" in banner


def test_a_part_that_comes_back_works_again(make_services):
    services = with_outage(make_services, "verifier")
    services.outage.set("verifier", False)
    _, cards = run_debate(services)
    assert cards[10]["verdict"] == SUPPORTED


# ------------------------------------------------------------------ the AI itself fails or misbehaves
def run_with_model(make_services, model):
    llm = BudgetedLlmClient(model, CallBudget(500))
    services = make_services(detector=LlmClaimDetector(llm), verifier=LlmVerifier(llm))
    return services, *run_debate(services)


class Model:
    """Detects a claim in the sentences about rent; the verifier answer is supplied."""
    def __init__(self, verifier_answer):
        self.verifier_answer = verifier_answer

    def complete_json(self, system, user):
        if "<transcript>" in user:
            return {"claims": [{"text": "Rents have doubled since 2020."}]} if "Rents" in user else {"claims": []}
        if isinstance(self.verifier_answer, Exception):
            raise self.verifier_answer
        return self.verifier_answer


def test_a_model_timeout_marks_the_card_unavailable(make_services):
    services, session, cards = run_with_model(make_services, Model(LlmUnavailable("timed out")))
    assert cards[4]["status"] == STATUS_UNAVAILABLE and cards[4]["verdict"] == NOT_ENOUGH
    assert services.review.get_banner(session.session_id)


@pytest.mark.parametrize("answer", [
    "not even a dictionary",
    {"verdict": "Maybe", "reason": "x", "cited_evidence_ids": [], "confidence": 0.9},
    {"verdict": "Supported", "reason": "x" * 400, "cited_evidence_ids": ["ST-02"], "confidence": 0.9},
    {"verdict": "Supported", "reason": "Rents rose.", "cited_evidence_ids": ["MADE-UP-ID"], "confidence": 0.9},
    {"verdict": "Supported", "reason": "Rents rose.", "cited_evidence_ids": [], "confidence": 0.9},
    {"verdict": "Supported", "reason": "Rents rose.", "cited_evidence_ids": ["ST-02"], "confidence": 7},
    {"verdict": "Supported", "reason": "Rents rose.", "cited_evidence_ids": ["ST-02"], "confidence": 0.2},
])
def test_a_poor_model_answer_never_becomes_a_verdict(make_services, answer):
    _, _, cards = run_with_model(make_services, Model(answer))
    assert cards[4]["verdict"] == NOT_ENOUGH and cards[4]["status"] != STATUS_UNAVAILABLE


def test_a_model_that_is_slow_does_not_stop_the_transcript(make_services, script):
    class Slow(Model):
        def complete_json(self, system, user):
            time.sleep(0.01)
            return super().complete_json(system, user)
    services, session, _ = run_with_model(make_services, Slow(LlmUnavailable("timed out")))
    assert len(services.pipeline.transcript.lines(session.session_id)) == len(script)


# ------------------------------------------------------------------ the screens
@pytest.fixture
def client_with_controls(make_services):
    base = make_services()
    services = make_services_with(base, demo_controls=True)
    app = create_app(services)
    app.testing = True
    return app.test_client(), services


def test_the_outage_controls_are_refused_unless_switched_on(services):
    client = create_app(services).test_client()
    assert client.post("/api/demo/outage", json={"component": "verifier", "broken": True}).status_code == 403
    assert services.outage.broken() == []


def test_the_outage_controls_work_when_switched_on(client_with_controls):
    client, services = client_with_controls
    assert client.post("/api/demo/outage", json={"component": "verifier", "broken": True}).get_json() == {"outages": ["verifier"]}
    assert services.outage.broken() == ["verifier"]
    assert client.post("/api/demo/outage", json={"component": "toaster", "broken": True}).status_code == 400


def test_the_live_page_reports_what_is_running_and_what_has_been_used(services):
    client = create_app(services).test_client()
    session = services.setup.create_session("T", ["housing"], ["rent"], ["city_stats", "factchecks"])
    services.runner.start(session.session_id, wait=True)
    data = client.get(f"/api/sessions/{session.session_id}/cards").get_json()
    assert data["usage"]["source_searches"] > 0
    assert data["usage"]["llm_mode"] == "standin" and data["usage"]["llm_calls"] == 0
    assert data["outages"] == []
