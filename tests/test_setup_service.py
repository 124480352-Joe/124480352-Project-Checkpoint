import pytest

from checkpoint.contracts import SESSION_CONFIGURED
from checkpoint.setup_service import SetupError


def test_a_valid_brief_creates_a_session_and_announces_it(services):
    heard = []
    services.bus.subscribe(SESSION_CONFIGURED, heard.append)
    session = services.setup.create_session("Debate", ["housing"], ["rent"], ["city_stats"])
    assert services.setup_store.get(session.session_id) == session
    assert len(heard) == 1 and heard[0].session_id == session.session_id
    assert heard[0].payload["source_ids"] == ["city_stats"]


def test_an_unknown_source_is_refused(services):
    with pytest.raises(SetupError, match="Unknown source"):
        services.setup.create_session("Debate", ["housing"], [], ["not_a_source"])


def test_an_empty_brief_is_refused(services):
    with pytest.raises(SetupError):
        services.setup.create_session("   ", ["housing"], [], ["city_stats"])
    with pytest.raises(SetupError):
        services.setup.create_session("Debate", [], [], ["city_stats"])


def test_more_than_three_topics_is_refused(services):
    with pytest.raises(SetupError, match="at most 3"):
        services.setup.create_session("Debate", ["a", "b", "c", "d"], [], ["city_stats"])


def test_at_least_one_source_is_needed(services):
    with pytest.raises(SetupError):
        services.setup.create_session("Debate", ["housing"], [], [])


def test_duplicate_terms_and_sources_are_cleaned_up(services):
    session = services.setup.create_session("Debate", ["Housing", "housing"], ["rent", " Rent "],
                                            ["city_stats", "city_stats"])
    assert session.brief.topics == ("Housing",)
    assert session.brief.key_terms == ("rent",)
    assert session.source_ids == ("city_stats",)


def test_a_refused_brief_does_not_announce_anything(services):
    heard = []
    services.bus.subscribe(SESSION_CONFIGURED, heard.append)
    with pytest.raises(SetupError):
        services.setup.create_session("", ["housing"], [], ["city_stats"])
    assert heard == []
