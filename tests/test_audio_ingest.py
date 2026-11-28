import time

from checkpoint.audio_ingest import RecordedAudioSource, make_placeholder_recording


def test_a_recording_is_cut_into_timed_chunks(tmp_path):
    path = make_placeholder_recording(tmp_path / "a.wav", 5)
    chunks = list(RecordedAudioSource(path, chunk_seconds=2, speed=0).chunks())
    assert [c.index for c in chunks] == [0, 1, 2]
    assert [c.start_s for c in chunks] == [0, 2, 4]
    assert chunks[-1].end_s == 5            # the last chunk is shorter
    assert all(c.data for c in chunks)


def test_playback_speed_controls_the_waiting(tmp_path):
    path = make_placeholder_recording(tmp_path / "a.wav", 1)
    started = time.time()
    list(RecordedAudioSource(path, chunk_seconds=0.5, speed=0).chunks())
    assert time.time() - started < 0.4       # speed 0 means no waiting
    started = time.time()
    list(RecordedAudioSource(path, chunk_seconds=0.5, speed=1).chunks())
    assert time.time() - started >= 0.9      # real time: about one second


def test_a_very_short_recording_gives_one_short_chunk(tmp_path):
    path = make_placeholder_recording(tmp_path / "a.wav", 0.25)
    chunks = list(RecordedAudioSource(path, chunk_seconds=2, speed=0).chunks())
    assert len(chunks) == 1 and chunks[0].end_s == 0.25
