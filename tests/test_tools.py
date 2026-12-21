"""Tests for the evaluation tools (D3): the scoring must be right, or the results mean nothing."""
import json
import wave
from types import SimpleNamespace

import pytest

from tools import evaluate, transcribe_check
from tools.metrics import (confusion, detection_summary, normalise, number_recall,
                           verdict_summary, word_error_rate)


def test_word_error_rate_counts_each_kind_of_mistake():
    assert word_error_rate("rents have doubled", "rents have doubled") == 0
    assert word_error_rate("rents have doubled", "rents have tripled") == pytest.approx(1 / 3)     # swapped word
    assert word_error_rate("rents have doubled", "rents doubled") == pytest.approx(1 / 3)          # missed word
    assert word_error_rate("rents doubled", "rents have doubled") == pytest.approx(1 / 2)          # extra word
    assert word_error_rate("", "") == 0 and word_error_rate("", "hello") == 1


def test_capitals_punctuation_and_thousands_commas_do_not_count_as_errors():
    assert normalise("Over 180,000 residents!") == ["over", "180000", "residents"]
    assert word_error_rate("Over 180,000 residents.", "over 180000 residents") == 0


def test_number_recall_checks_figures_one_by_one():
    assert number_recall("We built 640 homes in 2024", "we built 640 homes in 2023") == (1, 2)
    assert number_recall("no figures here", "anything") == (0, 0)
    assert number_recall("2 and 2", "just 2") == (1, 2)          # a figure heard once does not count twice


def test_verdict_summary_separates_the_kinds_of_mistake():
    pairs = [("Supported", "Supported"), ("Supported", "Contradicted"), ("Contradicted", "Not enough evidence"),
             ("Not enough evidence", "Supported"), ("Not enough evidence", "Not enough evidence")]
    s = verdict_summary(pairs)
    assert (s["correct"], s["total"]) == (2, 5)
    assert s["opposite_verdicts"] == 1          # Supported <-> Contradicted
    assert s["wrong_but_confident"] == 2        # the swap, and a verdict where there was none to give
    assert s["abstained"] == 2 and s["missed_checkable"] == 1


def test_confusion_table_has_every_label():
    table = confusion([("Supported", "Contradicted")])
    assert table["Supported"]["Contradicted"] == 1 and table["Contradicted"]["Supported"] == 0


def test_detection_summary():
    s = detection_summary([(True, True), (True, False), (False, True), (False, False), (False, False)])
    assert (s["true_claims_found"], s["claims_missed"], s["false_alarms"], s["correct_ignores"]) == (1, 1, 1, 2)
    assert s["precision"] == 0.5 and s["recall"] == 0.5


def test_the_labelled_set_is_well_formed(data_dir):
    data = json.loads((data_dir / "eval_set.json").read_text(encoding="utf-8"))
    ids = [i["id"] for i in data["verdicts"]] + [i["id"] for i in data["sentences"]]
    assert len(ids) == len(set(ids))
    assert {v["expected"] for v in data["verdicts"]} == {"Supported", "Contradicted", "Not enough evidence"}
    assert all(isinstance(s["is_claim"], bool) for s in data["sentences"])


def test_the_evaluation_runs_end_to_end_and_writes_its_results(tmp_path, make_services, data_dir, capsys):
    settings = make_services().settings
    eval_set = json.loads((data_dir / "eval_set.json").read_text(encoding="utf-8"))
    sentences, verdicts, calls = evaluate.run(eval_set, settings)
    assert len(sentences) == 16 and len(verdicts) == 30 and calls == 0
    text = evaluate.report(settings, sentences, verdicts, calls)
    assert "Correct:" in text and "Every claim" in text and "| V12 |" in text
    # the stand-ins were built for the example debate, so the claims taken from it must be right
    by_id = {v["id"]: v for v in verdicts}
    assert all(by_id[i]["got"] == by_id[i]["expected"] for i in ("V12", "V13", "V14", "V15", "V16", "V23"))


def test_a_broken_part_during_evaluation_is_counted_not_fatal(make_services, data_dir):
    settings = make_services().settings
    eval_set = json.loads((data_dir / "eval_set.json").read_text(encoding="utf-8"))
    from dataclasses import replace
    broken = replace(settings, outages=())
    original = evaluate.build_services

    def build(s):
        services = original(s)
        services.outage.set("verifier", True)
        return services
    evaluate.build_services = build
    try:
        _, verdicts, _ = evaluate.run({"sentences": [], "verdicts": eval_set["verdicts"][:3]}, broken)
    finally:
        evaluate.build_services = original
    assert all(v["got"] == "Not enough evidence" and v["error"] for v in verdicts)


# ---- speech check
class FakeTranscriber:
    def __init__(self, text_for_chunk):
        self.text_for_chunk = text_for_chunk

    def transcribe(self, chunk, key_terms, session_id):
        text = self.text_for_chunk.get(chunk.index)
        return [SimpleNamespace(text=text, start_s=chunk.start_s + 0.5, end_s=chunk.start_s + 2)] if text else []


def test_the_speech_check_scores_each_script_line(tmp_path):
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000 * 8)
    script = [{"line": 1, "text": "Rents have doubled since 2020", "start_s": 0, "end_s": 4},
              {"line": 2, "text": "We built 640 homes", "start_s": 4, "end_s": 8}]
    segments = transcribe_check.transcribe_file(path, FakeTranscriber({0: "Rents have doubled since 2020",
                                                                      1: "We built 604 homes"}), [], 4.0)
    result = transcribe_check.compare(script, segments)
    assert [round(r["wer"], 2) for r in result["rows"]] == [0.0, 0.25]
    assert (result["numbers_found"], result["numbers_total"]) == (1, 2)      # 2020 heard, 640 not
    assert "Word error rate" in transcribe_check.report(result, "base", path)


# ---- example audio
def test_the_example_audio_is_placed_on_the_timeline_and_noise_is_repeatable():
    np = pytest.importorskip("numpy")
    from tools.make_example_audio import RATE, assemble
    one = (np.ones(RATE) * 1000).astype("int16")                     # one second of tone
    samples, placed = assemble([(0.0, one), (0.5, one)])             # the second would overlap the first
    assert placed[0] == 0.0 and placed[1] == pytest.approx(1.3)       # pushed later, with a short pause
    assert samples.dtype == np.int16 and len(samples) >= int((2.3 + 2.0) * RATE) - 1
    noisy_a, _ = assemble([(0.0, one)], noise_db=10)
    noisy_b, _ = assemble([(0.0, one)], noise_db=10)
    assert (noisy_a == noisy_b).all() and not (noisy_a == assemble([(0.0, one)])[0]).all()
