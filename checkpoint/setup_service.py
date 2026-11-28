"""Setup Service: checks and stores the debate brief and the chosen sources,
starts a session and announces it on the event bus."""
import uuid

from checkpoint.contracts import (SESSION_CONFIGURED, Brief, Event, Session,
                                  SetupStore, SourceRegistry)

MAX_TOPICS = 3


class SetupError(ValueError):
    """The brief or the source choice is not acceptable."""


class InMemorySetupStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def save(self, session: Session) -> None:
        self._sessions[session.session_id] = session

    def get(self, session_id: str):
        return self._sessions.get(session_id)


def _clean(items) -> tuple[str, ...]:
    seen, out = set(), []
    for item in items or []:
        text = str(item).strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            out.append(text)
    return tuple(out)


class SetupService:
    def __init__(self, store: SetupStore, registry: SourceRegistry, bus) -> None:
        self._store = store
        self._registry = registry
        self._bus = bus

    def create_session(self, title: str, topics, key_terms, source_ids) -> Session:
        title = (title or "").strip()
        topics = _clean(topics)
        key_terms = _clean(key_terms)
        source_ids = _clean(source_ids)
        if not title:
            raise SetupError("The debate needs a title.")
        if not topics:
            raise SetupError("Add at least one topic.")
        if len(topics) > MAX_TOPICS:
            raise SetupError(f"Use at most {MAX_TOPICS} topics.")
        if not source_ids:
            raise SetupError("Choose at least one source.")
        known = {info.source_id for info in self._registry.catalogue()}
        unknown = [s for s in source_ids if s not in known]
        if unknown:
            raise SetupError("Unknown source: " + ", ".join(unknown))
        session = Session(uuid.uuid4().hex[:8], Brief(title, topics, key_terms), source_ids)
        self._store.save(session)
        self._bus.publish(Event(SESSION_CONFIGURED, session.session_id, session.session_id,
                                {"title": title, "source_ids": list(source_ids)}))
        return session
