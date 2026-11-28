from checkpoint.retriever import ParallelRetriever
from tests.fakes import BrokenSource, FixedSource, SlowSource, make_claim, make_evidence, make_info


def test_results_from_several_sources_are_merged_and_duplicates_removed():
    a = FixedSource(make_info("a", "a.example"), [make_evidence("E1", "a", "a.example"), make_evidence("E2", "a", "a.example")])
    same = make_evidence("E3", "b", "b.example")
    same = type(same)(**{**same.__dict__, "content_hash": "hashE1"})      # same fingerprint as E1
    b = FixedSource(make_info("b", "b.example"), [same, make_evidence("E4", "b", "b.example")])
    result = ParallelRetriever(1).retrieve(make_claim(), [a, b])
    assert sorted(e.evidence_id for e in result.evidence) == ["E1", "E2", "E4"]
    assert result.answered == ("a", "b")


def test_the_newest_evidence_comes_first():
    src = FixedSource(make_info("a", "a.example"), [make_evidence("old", published="2020-01-01"),
                                                     make_evidence("new", published="2025-01-01")])
    assert [e.evidence_id for e in ParallelRetriever(1).retrieve(make_claim(), [src]).evidence] == ["new", "old"]


def test_a_slow_source_times_out_and_the_others_still_count():
    fast = FixedSource(make_info("fast", "f.example"), [make_evidence("E1", "fast", "f.example")])
    slow = SlowSource(make_info("slow", "s.example"), [make_evidence("E2", "slow", "s.example")], delay=1.0)
    result = ParallelRetriever(0.1).retrieve(make_claim(), [fast, slow])
    assert [e.evidence_id for e in result.evidence] == ["E1"]
    assert result.timed_out == ("slow",) and result.answered == ("fast",)


def test_a_source_that_errors_is_reported_as_failed():
    ok = FixedSource(make_info("ok", "o.example"), [make_evidence("E1", "ok", "o.example")])
    result = ParallelRetriever(1).retrieve(make_claim(), [ok, BrokenSource(make_info("bad", "b.example"))])
    assert result.failed == ("bad",) and result.answered == ("ok",) and len(result.evidence) == 1


def test_when_every_source_fails_the_result_is_empty_not_an_error():
    result = ParallelRetriever(1).retrieve(make_claim(), [BrokenSource(make_info("a", "a.example")),
                                                          BrokenSource(make_info("b", "b.example"))])
    assert result.evidence == () and result.failed == ("a", "b")


def test_no_sources_gives_an_empty_result():
    assert ParallelRetriever(1).retrieve(make_claim(), []).evidence == ()
