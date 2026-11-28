import pytest

from checkpoint.source_registry import UnknownSourceError


def test_the_catalogue_lists_every_source(services):
    ids = [i.source_id for i in services.registry.catalogue()]
    assert ids == ["city_stats", "council_docs", "factchecks"]


def test_only_the_chosen_sources_are_handed_out(services):
    chosen = services.registry.resolve(["council_docs"])
    assert [s.info.source_id for s in chosen] == ["council_docs"]


def test_an_empty_choice_gives_no_sources(services):
    assert list(services.registry.resolve([])) == []


def test_the_same_source_ticked_twice_counts_once(services):
    chosen = services.registry.resolve(["factchecks", "factchecks"])
    assert len(chosen) == 1


def test_a_source_that_is_not_in_the_catalogue_is_refused(services):
    with pytest.raises(UnknownSourceError):
        services.registry.resolve(["city_stats", "made_up_site"])
