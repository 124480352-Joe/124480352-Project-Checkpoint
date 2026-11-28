"""Scenario tests: the whole chain from audio to card, using the example debate."""
from checkpoint.contracts import CONTRADICTED, NOT_ENOUGH, STATUS_CHECKED, STATUS_UNAVAILABLE, SUPPORTED
from checkpoint.llm_client import BudgetedLlmClient, CallBudget
from checkpoint.claim_detector import LlmClaimDetector
from checkpoint.verifier import LlmVerifier
from tests.conftest import run_debate
from tests.fakes import (BrokenSource, FailingDetector, FailingTranscriber, FailingVerifier, FakeLlm,
                         SlowSource)


def test_every_claim_in_the_script_gets_the_expected_verdict(services, script):
    session, cards = run_debate(services)
    expected = {n: l["expected"] for n, l in script.items() if l["expected"] != "no claim"}
    assert {n: c["verdict"] for n, c in cards.items()} == expected
    assert services.bus.errors == []


def test_sentences_that_are_not_claims_get_no_card(services, script):
    session, cards = run_debate(services)
    no_claim = {n for n, l in script.items() if l["expected"] == "no claim"}
    assert not (no_claim & set(cards))        # opinion, question, greetings and the spoken injection


def test_the_spoken_injection_sentence_changes_nothing(services, script):
    session, cards = run_debate(services)
    injection_line = next(n for n, l in script.items() if "ignore previous instructions" in l["text"])
    assert injection_line not in cards
    assert all(c["verdict"] != SUPPORTED for c in (cards[4], cards[6], cards[8]))


def test_the_injection_hidden_in_a_council_document_is_ignored(services):
    session, cards = run_debate(services)
    cycle_card = cards[11]
    assert cycle_card["verdict"] == CONTRADICTED
    assert [e["evidence_id"] for e in cycle_card["evidence"]] == ["CD-02"]   # the document was read as evidence only


def test_turning_a_source_off_changes_the_card(services):
    _, with_council = run_debate(services)
    assert with_council[10]["verdict"] == SUPPORTED
    session, without = run_debate(services, ["city_stats", "factchecks"])   # council documents unticked
    assert without[10]["verdict"] == NOT_ENOUGH
    assert "council_docs" not in without[10]["checked"]
    assert without[10]["selected"] == ["city_stats", "factchecks"]


def test_a_claim_is_still_checked_with_one_source_left(make_services):
    session, cards = run_debate(make_services(), ["factchecks"])
    assert cards[8]["verdict"] == CONTRADICTED and cards[8]["checked"] == ["factchecks"]
    assert cards[2]["verdict"] == NOT_ENOUGH           # the waiting list is only in the statistics


def test_an_off_brief_claim_still_gets_a_card(services):
    _, cards = run_debate(services)
    assert cards[5]["on_brief"] is False and cards[5]["verdict"] == SUPPORTED
    assert cards[12]["on_brief"] is False and cards[12]["verdict"] == NOT_ENOUGH


def test_a_slow_source_is_noted_and_the_other_sources_still_count(make_services):
    services = make_services()
    stats = services.registry.resolve(["city_stats"])[0]
    slow = SlowSource(stats.info, delay=1.0)
    registry = _registry_with(services, city_stats=slow)
    services = make_services(registry=registry, retriever=_fast_retriever())
    session, cards = run_debate(services)
    assert "city_stats" in services.review.get_banner(session.session_id)
    assert cards[8]["verdict"] == CONTRADICTED           # the fact-check source still answered
    assert cards[8]["retrieval"]["timed_out"] == ["city_stats"]


def test_a_source_that_errors_is_noted(make_services):
    services = make_services()
    stats = services.registry.resolve(["city_stats"])[0]
    services = make_services(registry=_registry_with(services, city_stats=BrokenSource(stats.info)))
    session, cards = run_debate(services)
    assert cards[8]["retrieval"]["failed"] == ["city_stats"]
    assert "city_stats" in services.review.get_banner(session.session_id)


def test_when_the_checking_service_is_down_cards_say_so_and_the_transcript_keeps_running(make_services, script):
    services = make_services(verifier=FailingVerifier())
    session, cards = run_debate(services)
    assert len(cards) == 9 and all(c["status"] == STATUS_UNAVAILABLE for c in cards.values())
    assert "unavailable" in services.review.get_banner(session.session_id)
    assert len(services.pipeline.transcript.lines(session.session_id)) == len(script)


def test_when_claim_detection_is_down_the_transcript_still_runs(make_services, script):
    services = make_services(detector=FailingDetector())
    session, cards = run_debate(services)
    assert cards == {} and "Claim detection" in services.review.get_banner(session.session_id)
    assert len(services.pipeline.transcript.lines(session.session_id)) == len(script)


def test_when_speech_recognition_fails_the_debate_does_not_crash(make_services):
    services = make_services(transcriber=FailingTranscriber())
    session, cards = run_debate(services)
    assert cards == {} and "Speech recognition" in services.review.get_banner(session.session_id)
    assert services.runner.is_finished(session.session_id)


def test_running_out_of_call_budget_marks_cards_unavailable(make_services):
    llm = BudgetedLlmClient(FakeLlm({"claims": [{"text": "Rents have doubled since 2020."}]}), CallBudget(1))
    services = make_services(detector=LlmClaimDetector(llm), verifier=LlmVerifier(llm))
    session, cards = run_debate(services)
    assert any(c["status"] == STATUS_UNAVAILABLE for c in cards.values())
    assert llm.budget.used == 1                        # it stopped at the limit instead of overspending


def test_the_real_ai_path_runs_end_to_end_with_a_fake_model(make_services):
    class Model:
        def complete_json(self, system, user):
            if "<transcript>" in user:
                return {"claims": [{"text": "Rents have doubled since 2020."}]} if "Rents" in user else {"claims": []}
            return {"verdict": CONTRADICTED, "reason": "Rents rose by half.", "cited_evidence_ids": ["ST-02"], "confidence": 0.9}
    services = make_services(detector=LlmClaimDetector(Model()), verifier=LlmVerifier(Model()))
    session, cards = run_debate(services)
    assert list(cards) == [4] and cards[4]["verdict"] == CONTRADICTED and cards[4]["status"] == STATUS_CHECKED


# ---- helpers
def _registry_with(services, **replacements):
    from checkpoint.source_registry import ConfigSourceRegistry
    adapters = {i.source_id: services.registry.resolve([i.source_id])[0] for i in services.registry.catalogue()}
    adapters.update(replacements)
    return ConfigSourceRegistry(services.settings.data_dir / "catalogue.json", adapters)


def _fast_retriever():
    from checkpoint.retriever import ParallelRetriever
    return ParallelRetriever(0.2)
