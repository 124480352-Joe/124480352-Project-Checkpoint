from checkpoint.contracts import AudioChunk
from checkpoint.standins.scripted_transcriber import ScriptedTranscriber


def transcriber(data_dir):
    return ScriptedTranscriber(data_dir / "debate_script.json")


def test_segments_come_back_with_text_and_timestamps_in_order(data_dir):
    segments = transcriber(data_dir).transcribe(AudioChunk(0, 0, 12, b"x"), ["rent"], "s1")
    assert [s.text for s in segments][:2] == ["Thank you all for coming tonight.",
                                              "We cut the housing waiting list by a third since 2022."]
    assert all(s.end_s > s.start_s for s in segments)
    assert [s.start_s for s in segments] == sorted(s.start_s for s in segments)
    assert all(s.session_id == "s1" for s in segments)


def test_a_chunk_with_no_speech_gives_no_segments(data_dir):
    assert transcriber(data_dir).transcribe(AudioChunk(99, 500, 502, b"x"), [], "s1") == []


def test_a_very_short_chunk_still_works(data_dir):
    assert len(transcriber(data_dir).transcribe(AudioChunk(0, 4, 4.5, b"x"), [], "s1")) == 1


def test_a_sentence_is_only_given_once(data_dir):
    t = transcriber(data_dir)
    first = t.transcribe(AudioChunk(0, 0, 10, b"x"), [], "s1")
    second = t.transcribe(AudioChunk(1, 10, 15, b"x"), [], "s1")
    assert len(first) == 2 and len(second) == 1
    assert not {s.segment_id for s in first} & {s.segment_id for s in second}
