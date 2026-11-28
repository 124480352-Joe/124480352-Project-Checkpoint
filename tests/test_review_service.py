import pytest

from checkpoint.contracts import (CONTRADICTED, STATUS_CHECKED, STATUS_CHECKING, Assessment,
                                  Brief, Session)
from checkpoint.review_service import (AlreadyDecided, CardNotFound, EvidenceNotOpened,
                                       ReviewError, SqliteReviewStore)
from tests.fakes import make_claim, make_evidence, make_retrieval

SESSION = Session("s1", Brief("Debate", ("housing",), ("rent",)), ("city_stats", "council_docs"))


def assessment(status=STATUS_CHECKED, verdict=CONTRADICTED):
    return Assessment("c1", verdict, "Because.", ("E1",), 0.9, ("src",), status)


def store_with_card(status=STATUS_CHECKED):
    store = SqliteReviewStore()
    store.save_card(SESSION, make_claim(), make_retrieval([make_evidence("E1")]), assessment(status))
    return store


def test_a_card_is_saved_with_its_evidence_and_the_source_choice():
    card = store_with_card().get_card("c1")
    assert card["verdict"] == CONTRADICTED
    assert card["selected"] == ["city_stats", "council_docs"]
    assert card["evidence"][0]["content_hash"] == "hashE1" and card["evidence"][0]["retrieved_at"]
    assert card["brief"]["title"] == "Debate"


def test_a_checking_card_is_updated_in_place_when_the_verdict_arrives():
    store = SqliteReviewStore()
    store.save_card(SESSION, make_claim(), None, Assessment("c1", "", "", (), 0.0, (), STATUS_CHECKING))
    assert store.get_card("c1")["status"] == STATUS_CHECKING
    store.save_card(SESSION, make_claim(), make_retrieval([make_evidence("E1")]), assessment())
    assert len(store.list_cards("s1")) == 1 and store.get_card("c1")["status"] == STATUS_CHECKED


def test_approving_needs_the_evidence_to_be_opened_first():
    store = store_with_card()
    with pytest.raises(EvidenceNotOpened):
        store.decide("c1", "approve")
    store.mark_evidence_opened("c1")
    assert store.decide("c1", "approve")["decision"] == "approve"


def test_a_card_cannot_be_decided_twice():
    store = store_with_card()
    store.mark_evidence_opened("c1")
    store.decide("c1", "approve")
    with pytest.raises(AlreadyDecided):
        store.decide("c1", "approve")
    with pytest.raises(AlreadyDecided):
        store.decide("c1", "reject")


def test_rejecting_does_not_need_the_evidence_to_be_opened():
    assert store_with_card().decide("c1", "reject", note="not clear")["decision"] == "reject"


def test_an_edit_needs_one_of_the_three_verdicts():
    store = store_with_card()
    with pytest.raises(ReviewError):
        store.decide("c1", "edit", edited_verdict="Maybe")
    assert store.decide("c1", "edit", edited_verdict="Supported")["edited_verdict"] == "Supported"


def test_there_is_no_verdict_to_approve_when_the_check_was_unavailable():
    store = store_with_card(status="check_unavailable")
    store.mark_evidence_opened("c1")
    with pytest.raises(ReviewError):
        store.decide("c1", "approve")


def test_an_unknown_card_or_decision_is_refused():
    store = store_with_card()
    with pytest.raises(CardNotFound):
        store.decide("nope", "reject")
    with pytest.raises(CardNotFound):
        store.mark_evidence_opened("nope")
    with pytest.raises(ReviewError):
        store.decide("c1", "publish")


def test_every_step_is_written_to_the_audit_trail():
    store = store_with_card()
    store.mark_evidence_opened("c1")
    store.mark_evidence_opened("c1")                     # opening twice is recorded once
    store.decide("c1", "approve", note="ok")
    assert [a["action"] for a in store.audit_trail("c1")] == ["evidence_opened", "approve"]


def test_a_banner_can_be_set_and_read():
    store = SqliteReviewStore()
    assert store.get_banner("s1") == ""
    store.set_banner("s1", "Something is down")
    assert store.get_banner("s1") == "Something is down"
