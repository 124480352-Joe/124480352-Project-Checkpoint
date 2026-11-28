"""Event Bus: the channel the stages use to pass work to each other.

In the target design this is a message broker. Here it is a simple queue inside
the application. Messages are handled one at a time, in the order they were
sent, which keeps the demo easy to follow and easy to test.
"""
import threading
from collections import deque
from typing import Callable

from checkpoint.contracts import EVENT_NAMES, Event

Handler = Callable[[Event], None]


class InProcessBus:
    def __init__(self) -> None:
        self._handlers: dict[str, list[Handler]] = {name: [] for name in EVENT_NAMES}
        self._queue: deque[Event] = deque()
        self._running = False
        self._lock = threading.RLock()
        self.errors: list[tuple[Event, Exception]] = []

    def subscribe(self, name: str, handler: Handler) -> None:
        if name not in self._handlers:
            raise ValueError(f"unknown event name: {name}")
        self._handlers[name].append(handler)

    def publish(self, event: Event) -> None:
        if event.name not in self._handlers:
            raise ValueError(f"unknown event name: {event.name}")
        with self._lock:            # only one thread works through the queue at a time
            self._queue.append(event)
            if self._running:
                return          # the loop below is already working through the queue
            self._running = True
            try:
                while self._queue:
                    current = self._queue.popleft()
                    for handler in list(self._handlers[current.name]):
                        try:
                            handler(current)
                        except Exception as err:   # one failing handler must not stop the rest
                            self.errors.append((current, err))
            finally:
                self._running = False
