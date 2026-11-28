import json
from pathlib import Path

import pytest

from checkpoint.adapters.council_documents import CouncilDocumentsAdapter
from checkpoint.adapters.fact_checks import FactChecksAdapter
from checkpoint.adapters.statistics import StatisticsAdapter
from tests.fakes import make_claim, make_info


def adapters(services):
    return {s.info.source_id: s for s in services.registry.resolve(
        ["city_stats", "council_docs", "factchecks"])}


def test_each_adapter_turns_its_source_into_evidence_records(services):
    found = adapters(services)
    assert [e.evidence_id for e in found["city_stats"].search(make_claim("Rents have doubled"))] == ["ST-02"]
    assert [e.evidence_id for e in found["council_docs"].search(make_claim("The transport budget is 31 million"))] == ["CD-01"]
    assert [e.evidence_id for e in found["factchecks"].search(make_claim("Bus fares have doubled"))] == ["FC-01"]


def test_an_unrelated_claim_finds_nothing(services):
    for adapter in adapters(services).values():
        assert adapter.search(make_claim("Our football club won 12 matches")) == []


def test_every_record_stays_inside_its_own_website(services):
    claim = make_claim("rent bus fare waiting list transport budget cycle lanes residents homes unemployment")
    for adapter in adapters(services).values():
        for item in adapter.search(claim):
            assert item.domain == adapter.info.domain
            assert item.url.split("/")[2] == adapter.info.domain
            assert item.source_id == adapter.info.source_id


def test_a_record_on_the_wrong_website_is_refused(tmp_path):
    bad = [{"evidence_id": "X1", "title": "t", "published": "2025-01-01", "url": "https://other.example/x",
            "text": "rent rose", "facts": [{"kind": "level", "keywords": ["rent"], "year": 2025, "value": 1}]}]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    adapter = StatisticsAdapter(make_info("city_stats", "stats.city.example"), path)
    with pytest.raises(ValueError):
        adapter.search(make_claim("rent"))


def test_an_empty_source_file_gives_no_evidence(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text("[]", encoding="utf-8")
    assert CouncilDocumentsAdapter(make_info("council_docs", "council.city.example"), path).search(make_claim("rent")) == []


def test_a_garbled_record_raises_an_error(tmp_path):
    path = tmp_path / "garbled.json"
    path.write_text(json.dumps([{"facts": [{"keywords": ["rent"]}]}]), encoding="utf-8")
    adapter = StatisticsAdapter(make_info("city_stats", "stats.city.example"), path)
    with pytest.raises(KeyError):
        adapter.search(make_claim("rent"))


def test_the_fact_check_adapter_ignores_records_that_are_not_claim_reviews(tmp_path):
    records = [{"@type": "Article", "evidence_id": "A1", "title": "t", "text": "rent",
                "url": "https://factchecks.example/a", "facts": [{"keywords": ["rent"]}]}]
    path = tmp_path / "fc.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    assert FactChecksAdapter(make_info("factchecks", "factchecks.example"), path).search(make_claim("rent")) == []


def test_each_record_carries_a_retrieval_time_and_a_fingerprint(services):
    item = adapters(services)["city_stats"].search(make_claim("Rents have doubled"))[0]
    assert item.retrieved_at.endswith("Z") and len(item.content_hash) == 16
