import pytest

from checkpoint.contracts import CLAIM_DETECTED, SEGMENT_READY, Event
from checkpoint.event_bus import InProcessBus


def test_handlers_receive_events_in_order():
    bus, seen = InProcessBus(), []
    bus.subscribe(SEGMENT_READY, lambda e: seen.append(e.correlation_id))
    for n in "abc":
        bus.publish(Event(SEGMENT_READY, "s1", n))
    assert seen == ["a", "b", "c"]


def test_unknown_event_name_is_refused():
    bus = InProcessBus()
    with pytest.raises(ValueError):
        bus.publish(Event("made.up", "s1", "x"))
    with pytest.raises(ValueError):
        bus.subscribe("made.up", lambda e: None)


def test_a_failing_handler_does_not_stop_the_others():
    bus, seen = InProcessBus(), []

    def broken(event):
        raise RuntimeError("boom")
    bus.subscribe(SEGMENT_READY, broken)
    bus.subscribe(SEGMENT_READY, lambda e: seen.append("second"))
    bus.publish(Event(SEGMENT_READY, "s1", "x"))
    assert seen == ["second"]
    assert len(bus.errors) == 1


def test_messages_sent_from_a_handler_wait_their_turn():
    bus, seen = InProcessBus(), []

    def first(event):
        seen.append("segment start")
        bus.publish(Event(CLAIM_DETECTED, "s1", "x"))
        seen.append("segment end")
    bus.subscribe(SEGMENT_READY, first)
    bus.subscribe(CLAIM_DETECTED, lambda e: seen.append("claim"))
    bus.publish(Event(SEGMENT_READY, "s1", "x"))
    assert seen == ["segment start", "segment end", "claim"]
