"""Review Service: stores each claim card and the journalist's decision on it,
with a record of the brief and the sources used for that debate.

Prototype: one SQLite database (in memory by default). The ReviewStore
interface is the same one a real database server would sit behind.
"""
import json
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Optional

from checkpoint.contracts import (STATUS_CHECKED, STATUS_CHECKING, STATUS_UNAVAILABLE,
                                  VERDICTS, Assessment, Claim, RetrievalResult, Session)

DECISIONS = ("approve", "edit", "reject")


class ReviewError(ValueError):
    pass


class CardNotFound(ReviewError):
    pass


class AlreadyDecided(ReviewError):
    pass


class EvidenceNotOpened(ReviewError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SqliteReviewStore:
    def __init__(self, path: str = ":memory:") -> None:
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS cards (
                    card_id TEXT PRIMARY KEY, session_id TEXT, speaker TEXT, start_s REAL,
                    original_text TEXT, claim_text TEXT, on_brief INTEGER,
                    status TEXT, verdict TEXT, reason TEXT, confidence REAL,
                    evidence_json TEXT, cited_json TEXT, checked_json TEXT,
                    selected_json TEXT, brief_json TEXT, retrieval_json TEXT,
                    evidence_opened INTEGER DEFAULT 0, decision TEXT DEFAULT '',
                    decision_note TEXT DEFAULT '', edited_verdict TEXT DEFAULT '',
                    created_at TEXT, decided_at TEXT DEFAULT '');
                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, card_id TEXT, action TEXT,
                    detail TEXT, at TEXT);
                CREATE TABLE IF NOT EXISTS banners (session_id TEXT PRIMARY KEY, text TEXT);
            """)

    # ------------------------------------------------------------- saving
    def save_card(self, session: Session, claim: Claim,
                  retrieval: Optional[RetrievalResult], assessment: Assessment) -> str:
        evidence = [
            {"evidence_id": e.evidence_id, "source_id": e.source_id, "title": e.title,
             "text": e.text, "url": e.url, "published": e.published,
             "retrieved_at": e.retrieved_at, "content_hash": e.content_hash}
            for e in (retrieval.evidence if retrieval else ())]
        retrieval_info = {"answered": list(retrieval.answered), "timed_out": list(retrieval.timed_out),
                          "failed": list(retrieval.failed)} if retrieval else {}
        brief = {"title": session.brief.title, "topics": list(session.brief.topics),
                 "key_terms": list(session.brief.key_terms)}
        with self._lock:
            existing = self._db.execute("SELECT card_id FROM cards WHERE card_id=?",
                                        (claim.claim_id,)).fetchone()
            values = (claim.session_id, claim.speaker, claim.start_s, claim.original_text,
                      claim.text, int(claim.on_brief), assessment.status, assessment.verdict,
                      assessment.reason, assessment.confidence, json.dumps(evidence),
                      json.dumps(list(assessment.cited_evidence_ids)),
                      json.dumps(list(assessment.sources_checked)),
                      json.dumps(list(session.source_ids)), json.dumps(brief),
                      json.dumps(retrieval_info))
            if existing is None:
                self._db.execute("""INSERT INTO cards (session_id, speaker, start_s, original_text,
                    claim_text, on_brief, status, verdict, reason, confidence, evidence_json,
                    cited_json, checked_json, selected_json, brief_json, retrieval_json,
                    card_id, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                                 values + (claim.claim_id, _now()))
            else:
                self._db.execute("""UPDATE cards SET session_id=?, speaker=?, start_s=?,
                    original_text=?, claim_text=?, on_brief=?, status=?, verdict=?, reason=?,
                    confidence=?, evidence_json=?, cited_json=?, checked_json=?, selected_json=?,
                    brief_json=?, retrieval_json=? WHERE card_id=?""", values + (claim.claim_id,))
            self._db.commit()
        return claim.claim_id

    # ------------------------------------------------------------- reading
    def _card(self, row: sqlite3.Row) -> dict:
        card = dict(row)
        for key in ("evidence_json", "cited_json", "checked_json", "selected_json",
                    "brief_json", "retrieval_json"):
            card[key[:-5]] = json.loads(card.pop(key) or "null")
        card["on_brief"] = bool(card["on_brief"])
        card["evidence_opened"] = bool(card["evidence_opened"])
        return card

    def list_cards(self, session_id: str) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM cards WHERE session_id=? ORDER BY start_s, card_id",
                                    (session_id,)).fetchall()
        return [self._card(r) for r in rows]

    def get_card(self, card_id: str) -> Optional[dict]:
        with self._lock:
            row = self._db.execute("SELECT * FROM cards WHERE card_id=?", (card_id,)).fetchone()
        return self._card(row) if row else None

    def audit_trail(self, card_id: str) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT action, detail, at FROM audit WHERE card_id=? ORDER BY id",
                                    (card_id,)).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------- decisions
    def mark_evidence_opened(self, card_id: str) -> None:
        with self._lock:
            row = self._db.execute("SELECT evidence_opened FROM cards WHERE card_id=?",
                                   (card_id,)).fetchone()
            if row is None:
                raise CardNotFound(card_id)
            if not row["evidence_opened"]:
                self._db.execute("UPDATE cards SET evidence_opened=1 WHERE card_id=?", (card_id,))
                self._db.execute("INSERT INTO audit (card_id, action, detail, at) VALUES (?,?,?,?)",
                                 (card_id, "evidence_opened", "", _now()))
                self._db.commit()

    def decide(self, card_id: str, decision: str, note: str = "", edited_verdict: str = "") -> dict:
        if decision not in DECISIONS:
            raise ReviewError("The decision must be approve, edit or reject.")
        with self._lock:
            row = self._db.execute("SELECT * FROM cards WHERE card_id=?", (card_id,)).fetchone()
            if row is None:
                raise CardNotFound(card_id)
            if row["decision"]:
                raise AlreadyDecided("This card already has a decision.")
            if decision == "approve":
                if row["status"] != STATUS_CHECKED:
                    raise ReviewError("There is no verdict to approve on this card.")
                if not row["evidence_opened"]:
                    raise EvidenceNotOpened("Open the evidence before approving.")
            if decision == "edit" and edited_verdict not in VERDICTS:
                raise ReviewError("Choose one of the three verdicts for the edit.")
            self._db.execute("""UPDATE cards SET decision=?, decision_note=?, edited_verdict=?,
                                decided_at=? WHERE card_id=?""",
                             (decision, note.strip(), edited_verdict if decision == "edit" else "",
                              _now(), card_id))
            self._db.execute("INSERT INTO audit (card_id, action, detail, at) VALUES (?,?,?,?)",
                             (card_id, decision, note.strip(), _now()))
            self._db.commit()
        return self.get_card(card_id)

    # ------------------------------------------------------------- banners
    def set_banner(self, session_id: str, text: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO banners (session_id, text) VALUES (?,?)",
                             (session_id, text))
            self._db.commit()

    def get_banner(self, session_id: str) -> str:
        with self._lock:
            row = self._db.execute("SELECT text FROM banners WHERE session_id=?", (session_id,)).fetchone()
        return row["text"] if row else ""
